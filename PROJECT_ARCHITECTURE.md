# Project architecture

## End-to-end workflows

```mermaid
flowchart TD
    subgraph Data["Input data: src/data/"]
        REV["review-other.json<br/>newline-delimited reviews"]
        META["meta-other.json<br/>business metadata"]
    end

    DP["DataProcessor<br/>stream raw or clean review chunks<br/>iterate business metadata"]
    REV --> DP
    META --> DP

    subgraph Customer["Customer semantic clustering"]
        CMAIN["src/main.py"] --> CBUILD["CustomerSemanticEmbeddingBuilder"]
        CBUILD --> CPROFILE["Nomic review embeddings<br/>aggregate all reviews by user"]
        CPROFILE --> CNPZ["outputs/customer_semantic_embeddings.npz"]
        CNPZ --> CC["CustomerClusteringWorkflow"]
        CC --> CREDUCE["UMAP<br/>cluster space + 2D/3D projections"]
        CREDUCE --> CHDB["HDBSCAN<br/>CPU or CUDA/cuML"]
        CHDB --> CEVAL["Evaluation<br/>persistence, membership, noise,<br/>cluster sizes, semantic coherence"]
        CHDB --> CALABEL["AspectBasedClusterLabeler<br/>review aspects + rating sentiment"]
        CEVAL --> COUT["Customer artifacts<br/>assignments, sizes, labels, metrics JSON,<br/>2D/3D plots, representative reviews"]
        CALABEL --> COUT
    end

    DP --> CBUILD
    DP --> CALABEL
    CNPZ --> CSTANDALONE["src/cluster_customers.py<br/>rerun clustering from saved vectors"]
    CSTANDALONE --> CC

    subgraph BusinessMeta["Business profile A: category + MISC"]
        BMAIN["src/business_workflow.py"] --> BBUILD["BusinessSemanticEmbeddingBuilder"]
        BBUILD --> BPROFILE["Nomic embedding of<br/>primary category + MISC attributes"]
        BPROFILE --> BNPZ["outputs/business_semantic_embeddings.npz"]
    end
    DP --> BBUILD

    subgraph BusinessReviews["Business profile B: category + MISC + reviews"]
        BRMAIN["src/business_review_workflow.py"] --> BRBUILD["BusinessReviewSemanticEmbeddingBuilder"]
        BRBUILD --> BRPROFILE["Embed each business's metadata<br/>and every review separately;<br/>average review vectors, combine profiles"]
        BRPROFILE --> BRNPZ["outputs/business_with_reviews/<br/>business_review_semantic_embeddings.npz"]
    end
    DP --> BRBUILD

    BNPZ --> BCLUSTER["BusinessClusteringWorkflow"]
    BRNPZ --> BCLUSTER
    BCLUSTER --> BREDUCE["UMAP<br/>cluster space + 2D/3D projections"]
    BREDUCE --> BHDB["HDBSCAN<br/>CPU or CUDA/cuML"]
    BHDB --> BEVAL["Same evaluation metrics<br/>as customer clustering"]
    BHDB --> BALABEL["BusinessAspectClusterLabeler<br/>primary categories + MISC aspects;<br/>sample reviews by business cluster"]
    BEVAL --> BOUT["Business artifacts in each workflow's output directory<br/>assignments, sizes, labels, metrics JSON,<br/>2D/3D plots, representative reviews"]
    BALABEL --> BOUT

    BNPZ --> BSTANDALONE["src/cluster_businesses.py"]
    BRNPZ --> BRSTANDALONE["src/cluster_business_reviews.py"]
    BSTANDALONE --> BCLUSTER
    BRSTANDALONE --> BCLUSTER
    DP --> BALABEL
```

## Source files

| File | Responsibility |
| --- | --- |
| `src/data_processing.py` | Read review JSONL in chunks, clean review fields, and iterate business JSONL records. |
| `src/compute.py` | Select CUDA, Apple MPS, or CPU for PyTorch models. |
| `src/customer.py` | Build customer behavioral features and customer semantic vectors. |
| `src/customer_clustering.py` | Reduce customer vectors with UMAP, cluster with HDBSCAN, evaluate, and plot. |
| `src/aspect_labeling.py` | Derive customer-cluster aspect labels and representative reviews. |
| `src/business.py` | Build category/MISC-only business vectors and category/MISC/review business vectors. |
| `src/business_clustering.py` | Cluster saved business vectors, evaluate, label, and generate plots and review examples. |
| `src/business_aspect_labeling.py` | Summarize business categories and MISC aspects and sample reviews. |
| `src/main.py` | Run the customer embedding and clustering workflow. |
| `src/cluster_customers.py` | Rerun customer clustering from saved vectors. |
| `src/business_workflow.py` | Run category/MISC-only business embeddings and clustering. |
| `src/cluster_businesses.py` | Rerun category/MISC-only business clustering from saved vectors. |
| `src/business_review_workflow.py` | Run business embeddings that include all business reviews, then cluster. |
| `src/cluster_business_reviews.py` | Rerun business-with-reviews clustering from saved vectors. |

PyTorch embeddings prefer CUDA, then Apple MPS, then CPU. UMAP and HDBSCAN use
CUDA through cuML when available; otherwise they run on CPU. `requirements.txt`
contains the cross-platform dependencies.
