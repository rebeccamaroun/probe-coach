# Retrieval-augmented generation

## rag.pipeline | The RAG pipeline
A RAG system first prepares documents: it splits them into chunks, computes an embedding for each chunk and stores them in an index. At question time it embeds the question, retrieves the closest chunks, inserts them in the prompt and asks the model to answer from them, ideally with citations.

## rag.vs_finetuning | RAG does not change the model
RAG places retrieved text in the prompt. The weights of the language model stay exactly the same. Fine-tuning, in contrast, continues training and updates weights. To refresh knowledge in a RAG system you update the document index, with no training run. RAG suits facts that change or must be cited. Fine-tuning suits a stable style, format or behaviour. The two can be combined.

## rag.similarity | Similar does not mean correct
Vector search ranks chunks by closeness in embedding space, for example with cosine similarity. A high score means that the texts are about similar things. It does not prove that the chunk answers the question, is up to date or is true. "The refund period is 14 days" and "The refund period is not 14 days" can have very close embeddings. Check relevance with a reranker or a grader, verify citations, and let the system abstain when the evidence is weak.

## rag.chunking | Choosing the chunk size
Small chunks are precise but can lose context. Large chunks keep context but mix several ideas, which blurs the embedding and fills the prompt with noise. Overlap avoids cutting an idea at a boundary, at the cost of a bigger index. Tune chunk size on a set of questions with known sources.

## rag.evaluation | Evaluating the two halves
Evaluate retrieval and generation separately. For retrieval, precision at k is the share of the k retrieved chunks that are relevant, and recall at k is the share of all relevant chunks found in the top k. For generation, check that each claim is supported by the retrieved text and that the answer addresses the question. When an answer is wrong, this split tells you which half to fix.
