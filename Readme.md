# Table Extraction with Attribute Recommendation 

## Introduction

This is the official code for our SIGMOD 2027 Round 2 paper: **TEAR: Table Extraction with Attribute Recommendation from Texts via Large Language Models.** Here is an [Arxiv preprint version](https://arxiv.org/pdf/2609.15205). And please check 'files/TEAR-complete-supplementary.pdf' in this repo for complete appendices, while please stick to the final camera ready version if any difference. 

Table extraction from texts is an important task for information systems, and recent approaches that prompt large language models (LLMs) with instructions have drawn great attention for their strong performance. Existing works have assumed the input texts to be table descriptions or specialized documents. However, these efforts have largely overlooked another prevalent category of texts, commonly found in news reports and social media: naturally occurring texts. Extracting tabular information from such texts poses two distinct challenges. First, high variability and the absence of explicit structural cues make fixed heuristic LLM prompts limited in precisely delineating extraction boundaries. Second, manually predefined schemas cannot capture open-ended, unseen attributes in naturally occurring text. 

![Motivation of TEAR](files/intro-source-texts.png)

In this paper, we propose a framework, TEAR, to address these challenges. It comprises two synergistic workflows: a Table Extraction Workflow that dynamically adapts instructions to overcome the limitation of heuristic instructions, and an Attribute Recommendation Workflow that discovers new attributes from texts to complement the heuristic schema. To our knowledge, TEAR is the first framework that supports automated text-driven attribute recommendation, enabling exploratory schema design for table extraction. 

![Framework of TEAR](files/framework.png)

---

## Dataset

The benchmark data is under `data/`. The `_clean.json` is the reviewed data; `_split.json` contains sample splits for complete schema split (level 0), and exploratory levels 1, 2, and 3; and the `_sd.json` contains the known attributes / new attributes splits for exploratory levels 1, 2, and 3. Under each exploratory level, we ensure that each ground truth test attribute appears in some of the test texts, and each ground truth validation attribute also appears in some of the validation texts, so a reasonable text-driven attribute recommendation system could discover them from text. Our dataset is a revised version, with original texts collected by [CACAPO-English](https://github.com/TallChris91/CACAPO-Dataset). The Conversation data is processed from [MultiWoz 2.4](https://aclanthology.org/2022.sigdial-1.34/). Please give credits to the creators if you use the data.

---

## Dependencies
Please refer to `requirements.txt`.

---

## Preparation

### 1. Obtain the surrogate model and previews
#### :snowflake: Use our previews
The surrogate model is used for proactive preview generation for demonstration retrieval and extraction prompting. We provide the previews at `surrogate_model/{domain}_{level}_{random_seed}/{header or value}_previews_{stage}.json`.

#### :boom: Train the model and generate previews by yourself
The code to obtain the model is developed based on this [repo](https://github.com/shirley-wu/text_to_table). *Please also refer to the original repo to set up environment.*

Here are the steps to train the model and generate the previews by yourself:
1. Download pretrained [bart.large](https://huggingface.co/facebook/bart-large).
2. Enter the working directory `surrogate_model/` and convert labeled samples to sequences (See `convert.py`). Note that our way to serialize the table is different from the original repo. This step creates data under `surrogate_data/`.
3. Configure and run `bash preprocess.sh`, which adds files to `surrogate_data/`.
4. Configure and run `bash train.sh`, which generates `{domain}_{level}_{seed}/checkpoint_average_best-3.pt`.
   - You can download some of the trained models at [tear-surrogate-model](https://huggingface.co/tlice/tear-surrogate-model/tree/main).
   - If this is supposed to be an updated model after recommendation, please set `--restore-file` to the previous checkpoint. Note that the IO to disk for storing checkpoints is the efficiency bottleneck compared to the training, so you may want to set `custom_train.py/min_train_epoch` to ignore some earlier checkpoints and accelerate the process.
5. Configure and run `bash infer.sh`, which adds files to `{domain}_{level}_{seed}/`.
6. Generate previews based on the inference (See `convert.py`).

### 2. Obtain the embedding
The embedding of texts is used for demonstration retrieval. We provide them as `embedding/_text_embedding.pt`. You can generate the embedding by yourself with [SFR-Embedding-Mistral](https://huggingface.co/Salesforce/SFR-Embedding-Mistral) and referring to `embedding.py`. The `embedding/_labeled_embedding.pt` is the embedding for attribute definition, which is only used for the Maximum Schema Similarity (MSS) baseline.

### 3. Configure the agentic LLMs
Download the [Qwen](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct), [Llama3-8B](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct), or [Llama3-70B](https://huggingface.co/meta-llama/Meta-Llama-3-70B-Instruct), and set `LLM_DIR` in `interact_llm.py` to your local directory. If you use other LLMs, you will also need to set up its terminators in `interact_llm.py: get_response_from_llm,  get_probability_from_llm`.

### 4. Configure for the dataset
If you use other datasets, you will need to provide some meta information about the tables. Specifically, in `schema.py`:
- `domain_entities`: Type of tables in the dataset.
- `schema_text`: The complete schema. If an attribute is not known under some exploratory level, our code will hide it during execution even if it is listed here.
- `discover_schema`: For AR, the tables you would like to expand columns.
- `relevance_prefix`: For AR, the Schema Prefix for that dataset.
- `ATTRIBUTE_DEFINITION`: For AR, the definition of attributes for the known schema. If an attribute is never known under any exploratory level, its item will not be used so you can omit it.

---

## Table Extraction
Configure the `--data_path`, `--work_dir`, `--embedding_path`, `--surrogate_checkpoint` and run:
```bash
python main.py --task extract --level 0
```
---

## Attribute Recommendation 

Under exploratory setting, level 1, 2 and 3.

```bash
python main.py --task extract --domain Weather --level 3
python main.py --task discover --domain Weather --level 3 --use_extracted <extracted-table>
python main.py --task integrate --domain Weather --level 3 
python main.py --task rank --domain Weather --level 3 
```
## Cite 

Please cite our paper if you find anything helpful! 🙂

```
@article{li2026tear,
author = {Li, Tong and Ding, Shuye and Wang, Jiachuan and Zhang, Yongqi and Li, Shuangyin and Chen, Lei and Li, Bo},
title = {TEAR: Table Extraction with Attribute Recommendation from Texts via Large Language Models},
year = {2026},
issue_date = {Month Year},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
volume = {4},
number = {6},
url = {https://doi.org/10.1145/3856374},
doi = {10.1145/3856374},
journal = {Proc. ACM Manag. Data},
month = dec,
articleno = {379},
numpages = {28},
keywords = {table extraction, attribute recommendation, text-to-table, large language models}
}
```
