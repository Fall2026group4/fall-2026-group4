# Cover letter: DRAFT for author approval (2026-12-01)

Not for sending until all four authors have approved the manuscript. Items in [square brackets] need a decision or
confirmation; in particular, the two declarations in the last section must not be made until every author has confirmed
them.

---

[Date]

The Editors
*Neural Networks*

Dear Editors,

We submit the manuscript "Reconstruction Is Not Faithfulness: Evaluating Information, Behavioural, and Causal
Preservation in Sparse Autoencoders" by Aditi Shukla, Amir Hossein Jafari, Dhruv Rai and Simbarashe Simbanegavi for
consideration as a [research paper — confirm the article type in the Guide for Authors].

**Problem.** Sparse autoencoders (SAEs) are widely used to interpret the internal activations of neural language models.
Interpretations made through an SAE assume that its reconstruction can stand in for the activation it replaces, yet SAEs
are trained and compared mainly on reconstruction error and sparsity. We ask what accurate reconstruction does and does
not guarantee.

**Approach.** We separate faithfulness into four properties, reconstruction, information preservation, behavioural
preservation and causal preservation, and measure each with its own control: norm-matched isotropic random errors for
behaviour; frozen and re-fitted readers with noise and PCA references for information; and, for causal preservation,
a decomposition of a located persona-instruction effect into reconstructed and error parts, tested against matched random
patches. We evaluate in-house ReLU, TopK and JumpReLU SAEs at every layer of GPT-2 Small, data-scaled and targeted
variants, and public Gemma Scope SAEs in Gemma-2-2B. Analyses from the measurement phase onwards were pre-registered, and
each result is labelled as a validation finding or a held-out test result.

**Main findings.** Within a layer, reconstruction error is associated with the damage caused by splicing the
reconstruction into the model, but its independent relationship with truth-information loss cannot be identified in our
design. SAE errors damage next-token prediction more than isotropic random errors of the same norm in most GPT-2 SAEs and
in every Gemma Scope SAE tested at 1,024-token contexts. Estimates of information loss depend strongly on the reader. For
one small causal effect, the reconstruction carries 93–97 % at an early site but 62–68 % at later sites. Retraining with
far more data, greater width and a new recipe improves reconstruction and behaviour on held-out data without a detectable
gain in truth information.

**Relevance to *Neural Networks*.** The paper concerns how internal representations of neural networks are analysed and
how much an approximating network (the SAE) preserves of the original network's information and computation. Its
recommendations, reporting each property separately, comparing with matched random errors, naming the reader and the
comparison constraint, and labelling evidence, apply to interpretability methods beyond SAEs.

**Limitations and negative results.** We report limitations prominently: the base GPT-2 SAEs were trained on about
100,000 unique tokens and had not converged; the behavioural reference is isotropic; the causal analysis concerns one
small effect, with depth and token position confounded; and the Gemma results depend on context length at the earliest
layers. We also report results that did not support our hypotheses: a truth-subspace penalty that helped in distribution
did not replicate on fresh data, and a test of SAE-specific mediation was inconclusive because its random-decoder
control also passed. We think these results are useful for the field because they show which conclusions current SAE
evaluations can and cannot support.

**Data and code.** All code, pre-registrations, result files and figure-generating scripts are public at
https://github.com/Fall2026group4/fall-2026-group4. [Checkpoints: "available on request from the corresponding author"
or the archive DOI, once one exists.]

**Declarations.** [Confirm with all authors before sending: "This manuscript is not under consideration elsewhere and has
not been published previously." and "All authors have approved the manuscript and agree with its submission."] The
manuscript includes a declaration of the use of AI-assisted tools.

[Suggested reviewers, if the journal requests them: to be chosen by the authors; none suggested here.]

Yours sincerely,

Aditi Shukla (corresponding author)
The George Washington University, Washington, DC, United States
as650@gwu.edu

on behalf of all authors
