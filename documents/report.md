# Technical Report: Fine-tuning and Preference Alignment of an LLM for Medical Triage

## Introduction

This project is part of an AI Engineer training program. Its objective is to design a medical triage system based on an open-source language model, trained and aligned using modern fine-tuning techniques. The entire work covers the full lifecycle of an LLM project, from data preparation to the deployment of an accessible inference API.

The choice of the medical domain imposes strict constraints in terms of data quality, methodological rigor, and explainability of results. The project relies exclusively on synthetic data to guarantee the complete absence of real patient data, while maintaining a sufficient level of clinical realism to evaluate model performance.

This technical report aims to describe in detail the technical choices, methods implemented, and results obtained during the three main phases of the project: data preparation, model training and alignment, and comparative evaluation.

## 1. Project Objectives

The primary goal of the project is to specialize a generalist language model for medical triage tasks while assessing the benefits of human preference alignment. More specifically, the project aims to build a bilingual structured medical instruction dataset for supervised fine-tuning, train a model via Supervised Fine-Tuning (SFT), apply Direct Preference Optimization (DPO) to improve the clinical quality of responses, and then objectively and qualitatively compare the performance of the resulting models.

An important secondary objective is to implement a reproducible and deployable architecture integrated into an MLOps workflow, with a functional CI/CD pipeline and an accessible inference endpoint.

## 2. Preparation of the Medical Instruction Dataset

The first phase of the project is dedicated to dataset preparation, as implemented in the notebook `01_dataset_preparation.ipynb`. This step is critical because dataset quality directly affects the performance of the fine-tuned model.

The dataset is designed as an instruction dataset, with a clear separation between instruction, context, and expected response. This format complies with the standards used by major LLM fine-tuning frameworks. The generated data are entirely synthetic and cover typical clinical cases of medical triage, in both French and English.

A quality control process is applied to verify field consistency, text lengths, and the absence of missing values. Although the data are synthetic, a demonstration of anonymization mechanisms is integrated, notably using simple regular expressions and the Presidio library, to show how the pipeline could be adapted to semi-real data in a future context.

The prepared datasets are exported locally for validation, then published on Hugging Face Hub as versioned datasets, ensuring reproducibility and direct access during subsequent phases.

## 3. Supervised Fine-Tuning of the Model (SFT)

The second phase of the project involves performing Supervised Fine-Tuning of the base model, as described in the notebook `02_sft_dpo_training.ipynb`. The choice was made to use LoRA to limit the number of trainable parameters and reduce memory consumption, while maintaining good adaptation capabilities of the model.

Supervised fine-tuning enables the model to acquire structured reasoning and vocabulary adapted to the targeted medical tasks, such as symptom explanation, differential diagnosis, or triage recommendation. The model obtained after SFT constitutes a first specialized version, serving as a baseline for comparison in the preference alignment phase.

## 4. Preference Alignment with DPO

To improve the perceived clinical quality of responses, a Direct Preference Optimization alignment phase is implemented. This method relies on a preference dataset composed of pairs of responses to the same prompt, one being considered clinically preferable to the other.

DPO training aims to adjust the model’s behavior by favoring clearer, more structured responses that better meet clinical expectations, without teaching it new factual knowledge. The final model, resulting from the combination of SFT and DPO, is merged to be directly usable for inference.

## 5. Comparative Evaluation of the Models

Evaluating model performance is a central phase of the project, as it measures the real impact of preference alignment compared to supervised fine-tuning alone. Since performance is partially subjective in a medical context, the evaluation was designed as a compromise between simple quantitative indicators and in-depth qualitative analysis.

The chosen approach is a direct comparison between two model variants: the model obtained solely via Supervised Fine-Tuning and the final model after applying Direct Preference Optimization. A sample of clinical prompts is extracted from the DPO dataset, ensuring that the evaluated situations correspond to cases where an explicit clinical preference exists.

For each prompt, both models independently generate a response. These response pairs are then analyzed according to multiple criteria, including clarity of explanation, reasoning structure, clinical relevance, and the ability to provide cautious and understandable triage recommendations. The results are exported as CSV and JSON files, stored in the `artifacts/evaluation` folder, to ensure traceability and reusability of the analyses.

The results show that the DPO-aligned model often produces more structured and concise responses that better follow explicit instructions. However, the evaluation also reveals critical failure cases, including task drift and factual hallucinations, highlighting the need for careful preference curation and additional safeguards in safety-critical domains such as healthcare.

The SFT model, while factually correct in most cases, tends to provide more raw responses, sometimes less explicit about uncertainties or diagnostic alternatives. This difference illustrates the specific contribution of preference alignment, which primarily affects form, information prioritization, and cautiousness of the discourse rather than medical knowledge itself.

## 6. Deployment and Exposure via API

The trained models are exposed via a FastAPI API, allowing separate testing of the SFT model and the SFT plus DPO model. Two distinct endpoints are provided to facilitate comparison under real usage conditions.

Deployment is automated via a GitLab CI/CD pipeline, with a Docker build stage and a deployment stage to Hugging Face Spaces. Large artifacts, such as models and datasets, are stored on Hugging Face Hub and are not versioned directly in the repository.

The actual deployment of the project involved the use of paid resources. To train the models, store large artifacts, and deploy a functional API, a Hugging Face Pro subscription was acquired, in addition to a cost of approximately 30 dollars over the duration of the project. This subscription enabled SSH access to servers adapted for fine-tuning, as well as storage of models and datasets on the Hugging Face Hub.

The vLLM inference engine, designed to optimize GPU usage through dynamic batching and paged attention mechanisms, was not deployed within this project. Although vLLM is particularly suited to high-traffic production environments, its use requires deploying a dedicated inference server, typically on an external cloud machine (AWS, GCP, or Azure), with additional financial costs and increased operational complexity.

Hugging Face Spaces infrastructure constraints do not allow running a persistent vLLM server alongside a FastAPI application. In the context of this academic project, intended for controlled demonstration and not for large-scale public exposure, inference via the Transformers library proved sufficient. This solution allows reliable qualitative evaluation, relevant comparison between SFT and DPO variants, and adequate stability for project needs.

Therefore, the choice not to use vLLM is deliberate and not a technical limitation. It is clearly identified as a future industrialization path, relevant in multi-user or high-request-volume contexts, but unnecessary considering the pedagogical objectives, the limited target audience, and the project's cost and time constraints.

## 7. Limitations and Perspectives

Despite encouraging results, several limitations must be highlighted. First, the project relies exclusively on synthetic data, which limits the representativeness of clinical situations compared to real-world data from medical practice. Although this constraint is deliberate and necessary for ethical and legal reasons, it implies that observed performance cannot be directly extrapolated to a real clinical context.

Moreover, the qualitative evaluation, although structured, retains an element of subjectivity. The absence of validation by healthcare professionals is a significant limitation, which could be addressed in a future phase by integrating expert feedback or more formal clinical evaluation protocols.

Improvement perspectives include several directions. From a data perspective, progressively introducing anonymized semi-real data could enrich case realism. On the modeling side, exploring more advanced DPO variants or complementary alignment techniques could strengthen model behavior robustness. Finally, on the system side, optimizing inference through dedicated solutions like vLLM, as well as implementing monitoring and logging mechanisms in production, would be key steps toward scaling in an institutional environment such as CHSA.

## Conclusion

This project demonstrates the technical and methodological feasibility of specializing a generalist language model for medical triage use cases by combining supervised fine-tuning and preference alignment. The adopted approach covers the entire lifecycle of an LLM project, from rigorous data collection to the deployment of an accessible inference service via an API.

The API-based evaluation conducted in the final phase of the project highlights both the benefits and the risks of preference alignment. While Direct Preference Optimization improves response structure and instruction adherence, it may also introduce instability when preferences are imperfectly specified, particularly in medical contexts where safety and factual correctness are paramount.

Comparative analysis highlights that DPO alignment brings significant added value—not in terms of pure medical knowledge, but in terms of discourse quality, information structuring, and clinical caution. These dimensions are essential in a medical context, where the manner of presenting information is as critical as its content.

The deliverables produced—including notebooks, versioned datasets, deployed models, the API, and the CI/CD pipeline—constitute a solid and reproducible foundation for a future AI-assisted medical triage system. This work paves the way for evolution toward real clinical environments, subject to strict ethical oversight and thorough validation by healthcare professionals.
