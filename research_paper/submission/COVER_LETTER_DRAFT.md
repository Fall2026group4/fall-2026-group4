# Cover letter: DRAFT for author approval (revised 2026-12-05)

**DRAFT — NOT APPROVED FOR SUBMISSION.** Do not send until all four authors have approved the manuscript and confirmed
the declarations in square brackets. The Editor-in-Chief's name is not given here; use the name shown in Editorial
Manager on the day of submission.

---

December 7, 2026

The Editor-in-Chief
*Neural Networks*

Dear Editor-in-Chief,

We submit the manuscript "Reconstruction Is Not Faithfulness: Evaluating Information, Behavioural, and Causal
Preservation in Sparse Autoencoders" by Aditi Shukla, Amir Hossein Jafari, Dhruv Rai and Simbarashe Simbanegavi for
consideration as an Original full-length Article in the section Mathematical and Computational Analysis [section to be
confirmed by the authors].

**Problem.** Sparse autoencoders (SAEs) are widely used to interpret the internal activations of neural language models.
Interpretations made through an SAE assume that its reconstruction can stand in for the activation it replaces, yet SAEs
are trained and compared mainly on reconstruction error and sparsity. We ask what accurate reconstruction does and does
not guarantee.

**Approach.** We measure four properties separately: reconstruction, information preservation, behavioural preservation
and causal preservation. Each has its own control: isotropic random errors of equal norm for behaviour; frozen and
re-fitted readers with noise and principal-component references for information; and, for causal preservation, a
decomposition of a located persona-instruction effect into reconstructed and error parts, tested against matched random
patches. We evaluate in-house ReLU, TopK and JumpReLU SAEs at every layer of GPT-2 Small, data-scaled and targeted
variants, and public Gemma Scope SAEs in Gemma-2-2B. Analyses from the measurement phase onwards were pre-registered, and
each result is labelled as a validation finding or a held-out test result.

**Main findings.** Within a layer, reconstruction error is associated with the damage caused by splicing the
reconstruction into the model, but its independent relationship with truth-information loss cannot be identified in our
design. SAE errors damage next-token prediction more than isotropic random errors of the same norm in most GPT-2 SAEs and
in every Gemma Scope SAE tested at 1,024-token contexts. Estimates of information loss depend strongly on the reader. For
one small causal effect, the reconstruction carries 93–97 % of the effect at an early site and 62–68 % at later sites.
Retraining with far more data, greater width and a new recipe improves reconstruction and behaviour on held-out data
without a detectable gain in truth information.

**Relevance to *Neural Networks*.** The paper concerns how the internal representations of neural networks are analysed,
and how much an approximating network (the SAE) preserves of the original network's information and computation. Its
recommendations (report each property separately, compare with matched random errors, name the reader and the
comparison constraint, label the evidence) apply to interpretability methods beyond SAEs.

**Limitations and negative results.** We report limitations prominently: the base GPT-2 SAEs were trained on about
100,000 unique tokens and had not converged; the behavioural reference is isotropic; the causal analysis concerns one
small effect, with depth and token position confounded; and the Gemma results depend on context length at the earliest
layers. We also report results that did not support our hypotheses: a truth-subspace penalty that helped in distribution
did not replicate on fresh data, and a test of SAE-specific mediation was inconclusive because its random-decoder control
also passed.

**Data and code.** All code, pre-registrations, result files and figure-generating scripts are public at
https://github.com/Fall2026group4/fall-2026-group4. All 897 registered SAE checkpoints have been recovered and verified
against their registered SHA-256 hashes; 512 checkpoints trained only on OpenWebText have been prepared for public
archival on Zenodo and are now publicly available under the MIT License (https://doi.org/10.5281/zenodo.24915440). The remaining 385
checkpoints are temporarily withheld: 357 fine-tuned on Geometry of Truth statements pending clarification of
redistribution permissions, and 28 fine-tuned on representation-engineering statements pending author agreement.

**Related material.** A longer course report on the same project (DATS 6501 Data Science Capstone, The George
Washington University) is held in the public project repository [authors to confirm whether it is public and whether
it must be declared]. It is not a peer-reviewed publication. No preprint of this manuscript has been posted.

**Declarations.** [Confirm with all authors before sending: "This manuscript is original, has not been published
previously and is not under consideration for publication elsewhere." and "All authors have approved the manuscript and
agree with its submission to *Neural Networks*."] The manuscript contains declarations of competing interests, funding,
data availability and the use of AI-assisted tools.

[Suggested reviewers, if requested by Editorial Manager: to be chosen by the authors; none suggested here.]

Yours sincerely,

Simbarashe Simbanegavi (corresponding author)
The George Washington University, Washington, DC, United States
s.simbanegavi@gwu.edu
[postal address and telephone to be supplied by the corresponding author]

on behalf of all authors
