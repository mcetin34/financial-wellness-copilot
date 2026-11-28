import sys
from pathlib import Path
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import agent

class DashboardTests(unittest.TestCase):
    def test_chroma_vector(self):
        c=agent.open_collection(ROOT)
        self.assertEqual(c.count(),666)
        sample=c.get(ids=["chunk_631"],include=["embeddings"])
        vector=sample["embeddings"][0]
        self.assertEqual(len(vector),384)
        self.assertEqual(c.query(query_embeddings=[vector.tolist()],n_results=3)["ids"][0][0],"chunk_631")

    def test_all_pages(self):
        from streamlit.testing.v1 import AppTest
        at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=45).run()
        self.assertFalse(at.exception)
        for page in ["Model Performance","AI Assistant","Agent Evaluation","Business Insights"]:
            at.sidebar.radio[0].set_value(page).run()
            self.assertFalse(at.exception, page)
            self.assertFalse(at.error, page)

if __name__=="__main__": unittest.main()
