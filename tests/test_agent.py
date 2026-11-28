import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace as NS
import json, unittest
import agent as a

class FakeMessage:
    def __init__(self, text=None, name=None, args="{}"):
        self.content=text
        self.tool_calls=[NS(id="t1",function=NS(name=name,arguments=args))] if name else []
    def model_dump(self,exclude_none=True):
        return {"role":"assistant","tool_calls":[{"id":"t1","type":"function","function":{"name":x.function.name,"arguments":x.function.arguments}} for x in self.tool_calls]}

class FakeClient:
    def __init__(self,*messages):
        self.record=[]
        def create(**kwargs):
            self.record.append(kwargs.copy() | {"messages":list(kwargs["messages"])})
            return NS(choices=[NS(message=messages[len(self.record)-1])])
        self.chat=NS(completions=NS(create=create))

class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tx=a.load_transactions()
        cls.package=a.load_model()
    def call(self,name,customer,args=None):
        return json.loads(a.execute_tool_safely(name,args or {},customer,self.tx,lambda:self.package,lambda q:[]))
    def test_scores(self):
        df=a.check_fraud(self.tx,self.package)
        self.assertEqual(df[df.FraudPrediction==1].TransactionID.tolist(),["T003","T004"])
    def test_no_records(self):
        self.assertEqual(self.call("get_suspicious_transactions","C999")["status"],"no_transactions")
    def test_no_flags(self):
        self.assertEqual(self.call("get_suspicious_transactions","C001")["status"],"no_suspicious_transactions")
    def test_spending(self):
        data=self.call("get_spending_summary","C001")["data"]
        self.assertEqual(sum(x["amount"] for x in data),16000)
    def test_id_override(self):
        self.assertEqual(self.call("get_customer_transactions","C001",{"customer_id":"C002"})["status"],"error")
    def test_guardrail(self):
        c=FakeClient(FakeMessage(name="get_suspicious_transactions"))
        h,l=[],[]
        answer=a.financial_agent("Şüpheli işlem?","C999",c,"test",self.tx,lambda:self.package,lambda q:[],h,l)
        self.assertIn("işlem kaydı bulunamadı",answer)
        self.assertEqual(l[0]["answer_source"],"guardrail")
        self.assertEqual(len(c.record),1)
        self.assertEqual(len(h),2)
    def test_llm_flow(self):
        c=FakeClient(FakeMessage(name="get_suspicious_transactions"),FakeMessage(text="İki şüpheli işlem."))
        h,l=[],[]
        answer=a.financial_agent("Şüpheli işlem?","C002",c,"test",self.tx,lambda:self.package,lambda q:[],h,l)
        self.assertEqual(answer,"İki şüpheli işlem.")
        self.assertEqual(len(c.record),2)
        self.assertEqual(c.record[1]["messages"][-1]["role"],"tool")
        self.assertEqual(l[0]["answer_source"],"llm")
    def test_citations(self):
        c=FakeClient(FakeMessage(name="search_financial_knowledge",args='{"query":"test"}'),FakeMessage(text="Kaynak bilgisi"))
        answer=a.financial_agent("Soru","C001",c,"test",self.tx,lambda:self.package,lambda q:[{"Metadata":{"source":"doc.pdf","page":2}}],[],[])
        self.assertIn("doc.pdf — PDF s. 2",answer)
if __name__=="__main__": unittest.main()
