"""Domain services used by APIs and agents.

Physical layout (by responsibility):

- identity/       auth, security
- shop/           store, numbering, commerce, tool_execution, shop_assistant, promotion_intent
- knowledge/      embeddings, knowledge_index, retrieval, retrieval_query, manual_faq, seed
- dialogue/       intent, business_questions, service_cases, customer_reply, reply_guard, reply_validation
- orchestration/  workflow, checkpoint, question_routing, confidence, llm, costs, metering
- ops/            analytics, performance
"""
