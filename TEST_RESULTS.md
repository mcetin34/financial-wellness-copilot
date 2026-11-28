# Verification
- Initial app: 10 automated tests passed in the development environment, including the model, customer tools, simulated agent flow, ChromaDB and five dashboard pages.
- Model portability patch: 8 agent tests passed; UBJSON conversion preserved demo model scores and feature importances.
- Windows local demo: C001 no flagged transactions; C001 transaction-history chat returned three synthetic rows; C002 direct transaction-history tool returned two rows totaling 1,450,000. Direct RAG search retrieved source passages using the embedding model and ChromaDB.
- Live LLM requests encountered an upstream/account rate limit; no claim of a completed live RAG test or cloud deployment.
