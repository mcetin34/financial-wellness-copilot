"""Financial Wellness Copilot — Task 6 dashboard ve demo uygulaması."""
from __future__ import annotations
import json
import os
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

import agent as ag

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
load_dotenv(ROOT / ".env")
st.set_page_config(page_title="Financial Wellness Copilot", page_icon="🏦", layout="wide")
st.markdown("""
<style>
.block-container {padding-top:2rem; padding-bottom:2rem; max-width:1450px;}
[data-testid="stMetric"] {background:#10223a08; border:1px solid #8494a333; border-radius:12px; padding:16px 18px;}
[data-testid="stSidebar"] {border-right:1px solid #8294a322;}
[data-testid="stCaptionContainer"] {line-height:1.5;}
</style>""", unsafe_allow_html=True)
COLOR = "#176D8C"
WARN = "#D97706"
RISK = "#C2414D"
PALETTE = ["#176D8C", "#62A89A", "#D97706", "#8B70A8"]

@st.cache_data
def read_csv(filename):
    return pd.read_csv(ROOT / filename)

@st.cache_data
def read_logs(filename):
    return json.loads((ROOT / filename).read_text(encoding="utf-8"))

@st.cache_resource
def model_package():
    return ag.load_model(ROOT)

@st.cache_resource
def rag_collection():
    return ag.open_collection(ROOT)

@st.cache_resource
def embedding_model():
    return ag.load_embedding_model()

def rag_search(query):
    return ag.search_financial_knowledge(query, rag_collection(), embedding_model())

def figure(fig, height=330):
    fig.update_layout(height=height, margin=dict(l=10,r=10,t=25,b=10), legend_title_text="")
    st.plotly_chart(fig, width="stretch")

def metric_text(x):
    return f"{100*x:.2f}%"

def amount(x):
    return f"{x:,.0f}".replace(",", ".")

def source_note():
    st.caption("Kaynak: Task 1–4 Classification notebook'unun kaydedilmiş çıktıları. Demo müşteri işlemlerinden hesaplanmamıştır.")

def demo_note():
    st.caption("Eğitim amaçlı sentetik işlem verileri. Para birimi belirtilmemiştir; gerçek bankacılık işlemi yapılmaz.")

with st.sidebar:
    st.markdown("## 🏦 Financial Copilot")
    st.caption("TRACK C  ·  CAPSTONE PROJECT")
    page = st.radio("Navigation", ["Overview", "Model Performance", "AI Assistant", "Agent Evaluation", "Business Insights"])
    st.divider()
    st.success("XGBoost · threshold 0.96")
    st.caption("4 araç · 666 kaynak parçası · 384 boyut")
    st.caption("DEMO — gerçek kişisel veya finansal veri girmeyin.")

transactions = read_csv("customer_transactions.csv")
st.title("Financial Wellness & Fraud Detection")
st.caption("Makine öğrenmesi  /  Risk analizi  /  RAG destekli finansal asistan")

if page == "Overview":
    st.header("Overview")
    typ = read_csv("data/type.csv")
    daily = read_csv("data/daily.csv")
    hourly = read_csv("data/hourly.csv")
    total, fraud = typ.Transactions.sum(), typ.Fraud.sum()
    a,b,c,d = st.columns(4)
    a.metric("Toplam işlem", amount(total))
    b.metric("Gerçek fraud etiketi", amount(fraud))
    c.metric("Fraud oranı", f"{100*fraud/total:.3f}%")
    d.metric("Simülasyon günü", len(daily))
    source_note()
    left,right = st.columns([1.05,1])
    with left:
        st.subheader("İşlem türüne göre fraud")
        typ["Oran (%)"] = typ.FraudRate * 100
        figure(px.bar(typ,x="Type",y="Oran (%)",hover_data=["Fraud","Transactions"],color_discrete_sequence=[COLOR]))
    with right:
        st.subheader("Fraud sınıf dağılımı")
        counts = read_csv("data/amount.csv")
        figure(px.pie(counts,names="Class",values="Transactions",hole=.65,color="Class",
                      color_discrete_map={"Normal":COLOR,"Fraud":RISK}))
    st.subheader("Zamana göre fraud oranı")
    mode = st.radio("Zaman birimi",["Simülasyon saati","Simülasyon günü"],horizontal=True)
    frame,key = (hourly,"Hour") if mode=="Simülasyon saati" else (daily,"Day")
    frame["Oran (%)"] = frame.FraudRate*100
    figure(px.line(frame,x=key,y="Oran (%)",markers=True,hover_data=["Transactions","Fraud"],color_discrete_sequence=[COLOR]))
    with st.expander("İşlem hacmi ve fraud sayısını incele"):
        figure(px.bar(frame,x=key,y="Transactions",color_discrete_sequence=[COLOR]))
        figure(px.bar(frame,x=key,y="Fraud",color_discrete_sequence=[RISK]))
        st.dataframe(frame,width="stretch",hide_index=True)
    st.info("Saat ve gün değerleri simülasyon zamanıdır; takvim tarihi değildir. Düşük işlem hacimli dönemlerde fraud oranı yüksek görünebilir (ör. 31. gün).")
    st.subheader("Demo müşteri verileri")
    demo_note()
    st.dataframe(transactions[["CustomerID","TransactionID","TransactionDate","Category","amount"]],hide_index=True,width="stretch")

elif page == "Model Performance":
    st.header("Model Performance")
    val = read_csv("data/validation.csv")
    test = read_csv("data/test.csv")
    selected = test.loc[test.Model=="XGBoost"].iloc[0]
    a,b,c,d = st.columns(4)
    a.metric("Test Recall",metric_text(selected.Recall),f"{(selected.Recall-.90)*100:+.2f} puan / hedef %90")
    b.metric("Test Precision",metric_text(selected.Precision))
    c.metric("Test ROC-AUC",f"{selected['ROC-AUC']:.5f}")
    d.metric("Test yanlış alarm",amount(selected.FP))
    st.warning("0.96 eşiği validation üzerinde seçildi. Test Recall %90 hedefinin altında kaldı; tarafsızlık için test sonucuna göre eşik değiştirilmedi.")
    tab1,tab2,tab3,tab4 = st.tabs(["Model comparison","Confusion matrix","Threshold analysis","Feature importance"])
    with tab1:
        st.subheader("Validation — dört model, aynı veri bölümü")
        m=val.melt(id_vars="Model",value_vars=["Precision","Recall","F1","ROC-AUC","Average Precision"],var_name="Metric",value_name="Score")
        figure(px.bar(m,x="Model",y="Score",color="Metric",barmode="group",color_discrete_sequence=PALETTE+["#566B8E"]),410)
        st.dataframe(val.round(5),hide_index=True,width="stretch")
        st.subheader("Operasyonel yük: yanlış alarm ve kaçırılan fraud")
        q,r=st.columns(2)
        with q: figure(px.bar(val,x="Model",y="FP",color_discrete_sequence=[WARN]))
        with r: figure(px.bar(val,x="Model",y="FN",color_discrete_sequence=[RISK]))
        st.subheader("Nihai test sonuçları")
        st.dataframe(test.round(5),hide_index=True,width="stretch")
        st.caption("Test sonuçları yalnızca notebook'ta test edilen XGBoost ve Autoencoder için gösterilir. Autoencoder test verisi önceki eşik çalışmasında da incelenmiştir. Autoencoder classification report ile confusion matrix çıktıları uyuşmadığı için bu tabloda Confusion Matrix (notebook hücresi 285) üzerinden yeniden hesaplanan Precision, Recall ve F1 kullanılmıştır.")
    with tab2:
        split=st.radio("Veri bölümü",["Validation","Test"],horizontal=True)
        options=val if split=="Validation" else test
        modelname=st.selectbox("Model",options.Model.tolist(),index=options.Model.tolist().index("XGBoost"))
        row=options.loc[options.Model==modelname].iloc[0]
        matrix=[[int(row.TN),int(row.FP)],[int(row.FN),int(row.TP)]]
        fig=go.Figure(go.Heatmap(z=matrix,x=["Normal","Fraud"],y=["Normal","Fraud"],text=matrix,texttemplate="%{text:,}",colorscale="Blues",showscale=False))
        fig.update_layout(xaxis_title="Tahmin",yaxis_title="Gerçek")
        fig.update_yaxes(autorange="reversed")
        figure(fig,380)
        st.caption(f"TN {amount(row.TN)} · FP {amount(row.FP)} · FN {amount(row.FN)} · TP {amount(row.TP)}")
    with tab3:
        all_thresholds=read_csv("data/thresholds.csv")
        name=st.selectbox("Validation modeli",val.Model.tolist(),index=2)
        subset=all_thresholds[all_thresholds.Model==name].sort_values("Threshold")
        chosen=float(val.loc[val.Model==name,"Threshold"].iloc[0])
        fig=px.line(subset,x="Threshold",y=["Precision","Recall","F1"],markers=True,color_discrete_sequence=PALETTE)
        fig.add_hline(y=.90,line_dash="dot",annotation_text="Recall hedefi %90")
        fig.add_vline(x=chosen,line_dash="dash",annotation_text="Seçilen eşik")
        figure(fig,390)
        cutoff=st.select_slider("Notebook'ta denenmiş eşik",options=subset.Threshold.tolist(),value=chosen,format_func=lambda v:f"{v:g}")
        row=subset.loc[subset.Threshold==cutoff].iloc[0]
        a,b,c,d=st.columns(4)
        a.metric("Recall",metric_text(row.Recall)); b.metric("Precision",metric_text(row.Precision))
        c.metric("Yanlış alarm (FP)",amount(row.FP)); d.metric("Kaçırılan fraud (FN)",amount(row.FN))
        st.caption("Bu kontrol yalnızca kayıtlı validation senaryolarını inceler. Canlı Agent'ın 0.96 eşiğini değiştirmez.")
        st.dataframe(subset.round(5),hide_index=True,width="stretch")
    with tab4:
        st.subheader("XGBoost — global feature importance")
        try:
            package=model_package()
            importance=pd.DataFrame({"Feature":package["feature_columns"],"Importance":package["model"].feature_importances_}).sort_values("Importance")
            figure(px.bar(importance,x="Importance",y="Feature",orientation="h",color_discrete_sequence=[COLOR]),430)
            st.caption("Kaynak: eğitilmiş XGBoost modelinin feature_importances_ özelliği (ağaç modelinin normalize edilmiş önem değerleri). Global önem bireysel kararın kesin açıklaması veya nedensellik değildir.")
            st.dataframe(importance.sort_values("Importance",ascending=False),hide_index=True,width="stretch")
        except Exception as e:
            st.error("Model yüklenemedi. requirements.txt paket sürümlerini, fraud_model.ubj ve fraud_preprocessing.joblib dosyalarını kontrol edin.")
            st.caption(type(e).__name__)
    source_note()

elif page == "AI Assistant":
    st.header("AI Assistant")
    demo_note()
    choices=sorted(transactions.CustomerID.unique().tolist())+["C999"]
    customer=st.selectbox("Aktif demo müşteri",choices,help="C999: işlem kaydı olmayan örnek. Bu seçim gerçek kimlik doğrulama değildir.")
    st.caption("Demo hesap seçimi dışında bir müşteriye erişim yoktur. Her tarayıcı oturumunun hafızası ayrıdır.")
    histories=st.session_state.setdefault("histories",{})
    live_logs=st.session_state.setdefault("live_logs",[])
    history=histories.setdefault(customer,[])
    key=os.getenv("OPENROUTER_API_KEY","").strip()
    model_name=os.getenv("OPENROUTER_MODEL",ag.DEFAULT_LLM).strip() or ag.DEFAULT_LLM
    live, direct, examples = st.tabs(["Canlı sohbet","Doğrudan araç testi","Örnek konuşmalar"])
    with live:
        if key:
            st.success("API anahtarı tanımlı · " + model_name)
        else:
            st.warning("Canlı sohbet için yerel .env dosyasına veya Streamlit Cloud Secrets alanına OPENROUTER_API_KEY tanımlayın. Diğer sekmeler API anahtarı olmadan kullanılabilir.")
        if st.button("Bu müşterinin sohbet hafızasını temizle"):
            history.clear()
            st.rerun()
        st.caption("Örnek: Hesabımda şüpheli işlem var mı? • Harcamalarımı özetler misin? • Dolandırıcılıktan nasıl korunabilirim?")
        for msg in history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
        query=st.chat_input("Finansal bir soru sor (yalnızca demo veri)",disabled=not bool(key),key="agent_chat")
        if query:
            with st.chat_message("user"): st.markdown(query)
            with st.chat_message("assistant"):
                with st.spinner("Agent araçları değerlendiriyor…"):
                    from openai import OpenAI
                    client=OpenAI(base_url="https://openrouter.ai/api/v1",api_key=key,timeout=90,max_retries=1)
                    answer=ag.financial_agent(query,customer,client,model_name,transactions,model_package,rag_search,history,live_logs)
                st.markdown(answer)
            last=live_logs[-1]
            st.caption("Cevap kaynağı: "+str(last["answer_source"])+" · Durum: "+last["status"])
        active_logs=[x for x in live_logs if x["customer_id"]==customer]
        if active_logs:
            with st.expander("Son araç çağrıları ve sonuçları"):
                st.json(active_logs[-1]["tool_calls"])
            st.download_button("Bu müşterinin canlı demo loglarını indir",json.dumps(active_logs,ensure_ascii=False,indent=2),"live_agent_logs.json","application/json")
    with direct:
        st.info("Bu bölüm LLM çağırmadan Python araçlarını doğrudan çalıştırır. RAG sorgusu ilk seferde embedding modelini indirebilir.")
        name=st.selectbox("Araç",["get_suspicious_transactions","get_customer_transactions","get_spending_summary","search_financial_knowledge"])
        args={}
        if name=="search_financial_knowledge":
            q=st.text_input("Bilgi tabanı sorusu","Dolandırıcılıktan nasıl korunabilirim?")
            args={"query":q}
        if st.button("Aracı çalıştır",key="direct_tool"):
            with st.spinner("Araç çalışıyor…"):
                result=ag.execute_tool_safely(name,args,customer,transactions,model_package,rag_search)
            payload=json.loads(result)
            response=ag.deterministic_tool_answer(name,result)
            if response: st.info(response)
            elif name=="search_financial_knowledge":
                for item in payload["data"]:
                    with st.expander(f'{item["ID"]} · PDF s. {item["Metadata"]["page"]} · distance {item["Distance"]:.4f}',expanded=True):
                        st.caption(item["Metadata"]["source"])
                        st.write(item["Document"])
            else:
                table=pd.DataFrame(payload["data"])
                if name=="get_suspicious_transactions":
                    st.warning("Model tarafından işaretlenen işlemler; kesin dolandırıcılık kanıtı değildir. Tanımadığınız işlem için bankanızla görüşün.")
                st.dataframe(table,hide_index=True,width="stretch")
                if "amount" in table: st.metric("Toplam işlem tutarı",amount(table.amount.sum()))
                if name=="get_spending_summary": st.caption("Para transferi tüketim harcaması olarak değerlendirilmemelidir.")
            with st.expander("Ham JSON"): st.json(payload)
    with examples:
        st.info("Notebook'ta kaydedilmiş örneklerdir; canlı model cevabı değildir.")
        logs=read_logs("agent_logs_after.json")
        matching=[x for x in logs if x["customer_id"]==customer]
        for i,item in enumerate(matching):
            with st.expander(item["query"],expanded=i==0):
                st.markdown(item["answer"])
                st.caption("Cevap kaynağı: "+str(item.get("answer_source","llm")))
                st.json(item.get("tool_calls",[]),expanded=False)

elif page == "Agent Evaluation":
    st.header("Agent Evaluation")
    evaluation=read_csv("agent_evaluation.csv")
    before=evaluation.Before.value_counts()
    after=evaluation.After.value_counts()
    a,b,c,d=st.columns(4)
    a.metric("Önce · tam başarılı",f'{before.get("Pass",0)}/{len(evaluation)}')
    b.metric("Sonra · tam başarılı",f'{after.get("Pass",0)}/{len(evaluation)}',f'{(after.get("Pass",0)-before.get("Pass",0))/len(evaluation)*100:+.1f} puan')
    c.metric("Kısmen başarılı",str(after.get("Partial",0)))
    d.metric("Başarısız",str(after.get("Fail",0)),f'{after.get("Fail",0)-before.get("Fail",0):+d}')
    frame=pd.DataFrame([{"Phase":phase,"Result":status,"Count":int(values.get(status,0))} for phase,values in [("Before",before),("After",after)] for status in ["Pass","Partial","Fail"]])
    figure(px.bar(frame,x="Phase",y="Count",color="Result",barmode="stack",text="Count",color_discrete_map={"Pass":"#188568","Partial":WARN,"Fail":RISK}))
    st.dataframe(evaluation,hide_index=True,width="stretch")
    st.caption("Dokuz senaryoda manuel değerlendirme; model accuracy veya üretim güvenliği garantisi değildir.")
    st.download_button("Değerlendirme CSV indir",evaluation.to_csv(index=False),"agent_evaluation.csv","text/csv")
    phase=st.radio("Konuşma kayıtları",["After","Before"],horizontal=True)
    logs=read_logs("agent_logs_"+phase.lower()+".json")
    summary=pd.DataFrame([{ "Customer":x["customer_id"],"Question":x["query"],"Tools":", ".join(t["function"] for t in x["tool_calls"]),
                           "Source":x.get("answer_source","llm"),"Status":x["status"]} for x in logs])
    st.dataframe(summary,hide_index=True,width="stretch")
    selected=st.selectbox("Detaylı konuşma",list(range(len(logs))),format_func=lambda i:f'{i+1}. {logs[i]["customer_id"]} · {logs[i]["query"]}')
    item=logs[selected]
    st.markdown(item["answer"])
    with st.expander("Araç çağrıları / Grounding kanıtı",expanded=True): st.json(item["tool_calls"])
    st.download_button("Konuşma JSON indir",json.dumps(logs,ensure_ascii=False,indent=2),f"agent_logs_{phase.lower()}.json","application/json")
    st.subheader("Guardrail bulguları")
    st.success("C999: işlem kaydı yok → Python cevabı. C001: şüpheli işlem yok → Python cevabı. C002: riskli işlemler → normal LLM akışı.")
    st.warning("Kalan sınırlamalar: para birimi varsayımları, tüketim harcaması/transfer ayrımı, tam kaynak adı ve ülke bağlamı. Bu dashboard'daki yeni prompt ve kaynak listesi ek önlemlerdir; eski test skorları bunları ayrıca ölçmez.")

else:
    st.header("Business Insights")
    st.subheader("Model seçimi ve iş etkisi")
    val=read_csv("data/validation.csv").set_index("Model")
    test=read_csv("data/test.csv").set_index("Model")
    xg=val.loc["XGBoost"]; rf=val.loc["Random Forest"]; lr=val.loc["Logistic Regression"]
    a,b,c=st.columns(3)
    a.metric("RF'ye göre FP azalması",metric_text(1-xg.FP/rf.FP))
    b.metric("LR'ye göre FP azalması",metric_text(1-xg.FP/lr.FP))
    c.metric("XGBoost test FN",amount(test.loc["XGBoost","FN"]))
    st.markdown("""
- **Karar:** XGBoost, validation üzerinde 0.96 eşikte %90 Recall hedefini koruyarak en yüksek F1 ve en düşük yanlış alarm sayısını sağladı.
- **Maliyet:** Yanlış pozitifler inceleme yükü ve müşteri sürtünmesi yaratır. Yanlış negatifler ise kaçırılan risk anlamına gelir.
- **Sınırlama:** Test Recall hedefin altındadır; model tahmini otomatik hesap kapatma veya kesin dolandırıcılık kararı için kullanılmamalıdır.
- **Autoencoder:** Normal işlemler üzerinden anomali öğrenmiştir; yüksek false-positive yükü nedeniyle tek başına operasyonel model olarak seçilmemiştir.
- **FRED:** Simülasyon zamanının gerçek takvim tarihiyle eşlememesi nedeniyle makroekonomik seriyle doğrudan birleştirilmemiştir.
""")
    st.subheader("Varsayımsal operasyon maliyeti — validation")
    st.caption("Maliyet değerleri örnek senaryo girdileridir; gerçek banka maliyeti değildir.")
    a,b=st.columns(2)
    fp_cost=a.number_input("Yanlış alarm başına maliyet",min_value=0.0,value=10.0,step=1.0)
    fn_cost=b.number_input("Kaçırılan fraud başına maliyet",min_value=0.0,value=1000.0,step=10.0)
    cost=val.reset_index()
    cost["FP cost"]=cost.FP*fp_cost;cost["FN cost"]=cost.FN*fn_cost
    figure(px.bar(cost,x="Model",y=["FP cost","FN cost"],barmode="stack",color_discrete_sequence=[WARN,RISK]))
    st.subheader("Güvenlik ve sonraki adımlar")
    st.markdown("""
- Gerçek kimlik doğrulama ve sunucu tarafında müşteri yetkilendirmesi.
- Model kalibrasyonu, drift izleme, yeni verilerle validation ve maliyet temelli eşik optimizasyonu.
- Kritik tutar hesapları ile para birimi ve kaynak doğrulamasının kod seviyesinde genişletilmesi.
- Türkiye'ye özgü güncel finansal kaynaklar ve daha geniş grounding testleri.
- Güvenli API sağlayıcısı, kişisel verilerin korunması, erişim kontrollü loglama.
""")
    st.info("Bu çalışma eğitim amaçlı demo sistemidir. Gerçek para kaybını, üretim güvenliğini veya modelin her yeni verideki başarısını garanti etmez.")
