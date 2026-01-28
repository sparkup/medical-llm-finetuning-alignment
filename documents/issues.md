# Issues Encountered and Technical Improvements, Project 14

This document summarizes all technical, conceptual, and operational challenges faced during Project 14. It serves as a record of analysis and justification for the decisions made throughout the project, from data preparation to deployment and evaluation of the SFT and DPO models.

## 1. Computing Constraints and GPU Resource Management

One of the first major problems was related to the hardware limitations of the GPU server used.

Several operations suggested in Hugging Face examples—particularly some power computations and LoRA merges—exceeded the available memory capacity. These errors made it impossible to run certain notebooks in their original form.

To address this, it was necessary to:

- analyze internal calls to Hugging Face libraries,
- adapt model loading with reduced precision,
- split heavy steps into independent blocks,
- comment out or selectively rerun certain blocks in case of memory errors.

This led to a complete reorganization of the training pipeline to make it compatible with realistic infrastructure.

## 2. Initial Inconsistencies in SFT Dataset Preparation

During the first runs of notebook 1, the final number of SFT examples was much lower than expected, well below the target of 5000 examples.

Multiple causes were identified:

- overly strict filters removing a large portion of the data,
- schema differences between source datasets,
- partially incorrect conversions for some data subsets.

Resolving this issue required an almost complete rewrite of the preparation notebook, with explicit harmonization of fields and intermediate validation at each step.

## 3. Significant Imbalance Between French and English Languages

Although the project aimed for a bilingual medical corpus, the initial data distribution was highly unbalanced, with an overwhelming majority of English data.

Without correction, this imbalance was directly reflected in SFT, severely degrading the model's performance in French.

A rebalancing logic was therefore introduced, with explicit control over the proportion of each language when building the final corpus.

## 4. Handling Missing Clinical Cases in MediQAL

Some entries in the MediQAL dataset do not contain a clinical case description. In the first version of the converter, these missing values literally appeared as `Cas clinique : None` in the SFT instructions.

This degraded the quality of the corpus, so a conditional logic was added to:

- ignore empty fields,
- reconstruct instructions in a clean and readable way.

## 5. Normalization of the Source Field

The values of the `source` field were not uniform across different converters, with spelling variants for the same dataset.

This lack of consistency made subsequent analysis or filtering more complex. Strict normalization of source names was therefore implemented throughout the pipeline.

## 6. Excessive Size of the DPO Dataset

The UltraMedical Preference dataset provides a very large number of preference pairs. As it stood, DPO training was too long and disproportionate compared to the SFT corpus size.

Controlled subsampling was introduced to:

- reduce computational load,
- maintain a good balance between supervised learning and preference alignment.

## 7. Critical Error in DPO Pair Construction

A major bug was identified during DPO data analysis: some examples contained `prompt`, `chosen`, and `rejected` fields that were strictly identical.

In such cases, the DPO algorithm cannot learn, as no preference is expressed. The root cause was incorrect extraction of conversation messages, where only the user message was selected.

The fix involved:

- explicitly extracting assistant responses,
- ensuring that `chosen` and `rejected` correspond to two distinct outputs.

## 8. Side Effects Related to Anonymization

The anonymization step, though necessary for a medical project, introduced several side effects:

- identical transformations on different fields,
- loss of semantic variability,
- accidental collisions between examples.

These issues were corrected by more precise handling of empty fields, as well as strict separation of processing applied to different textual fields.

## 9. Management of Tokens and Hugging Face Repositories

The project involved handling several Hugging Face repositories, models, datasets, and Spaces. Recurring errors appeared during the first pushes, notably due to:

- accidental presence of tokens in notebooks,
- automatic rejection by Hugging Face pre-receive hooks,
- distinction between public and private repositories.

Strict hygiene was adopted thereafter, using secrets and removing all sensitive keys from Git history.

## 10. SFT vs DPO Comparison and Subjectivity in Evaluation

One of the conceptually delicate points of the project is the comparison between an SFT model and a DPO model. The notion of "better" is fundamentally subjective in a medical context.

To address this challenge, a dedicated evaluation notebook was created, based on:

- identical prompts,
- qualitative comparison of responses,
- simple indicators such as length, structure, and caution in responses.

This approach allows decisions to be justified without claiming formal clinical evaluation.

## Conclusion

This project highlighted the real complexity of an LLM fine-tuning pipeline, especially in a medical context.

The challenges encountered concerned:

- data,
- computing resources,
- alignment methods,
- deployment,
- and evaluation.

Solving these problems led to a robust, documented, and reproducible pipeline, providing a solid foundation for a thesis defense and for future industrial developments.
