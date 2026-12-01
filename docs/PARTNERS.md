# Visual Health — summary for research partners

*Status on 30 November 2026. Research prototype by Marc Su (M2 MMMEF, Université Paris 1
Panthéon-Sorbonne). Not a medical device, no clinical validation, non-commercial use only.*

## In one sentence

Visual Health evaluates existing medical-imaging foundation models, kept frozen, on screening
tasks from retinal and skin images, with analysis plans fixed before any computation and
external validation on datasets not used to train the classifier, checked against the
foundation models' documented pre-training data.

## The approach

- **No new large model is trained.** Images go through a publicly available foundation model
  (RETFound or RETFound-Green for fundus photographs, PanDerm for dermoscopy). A small linear
  classifier is trained on top of the image representations. This needs few labelled images
  and little computing power.
- **Plans fixed before computation.** For each question, the analysis plan and its success
  criterion are written, time-stamped and approved by the supervisor before any result is
  seen. Each confirmation is run once; nothing is tuned after reading the results.
- **Three separate safeguards.** (1) *Splitting*: training and test are split by patient where
  a patient identifier exists; otherwise near-duplicate images are grouped before the split.
  (2) *Uncertainty*: 95% confidence intervals use a bootstrap that resamples patients (or
  images when no identifier exists), so correlated eyes count once. (3) *Independence*: each
  external dataset is checked against the foundation model's pre-training data; when the
  model's authors evaluated on it themselves, this is declared.
- **Leakage checks.** Near-duplicate images are detected and grouped before any split, and
  external datasets are checked against the models' pre-training data.

## What we have measured

All results come from public datasets. "External" means a dataset not used for training.

| Task | Main result (external data) | Main limitation |
|---|---|---|
| Diabetic retinopathy screening (fundus) | Detects 83% (Messidor-2), 96% (IDRiD) and 95% (DeepDRiD) of retinopathy cases | About one image without retinopathy in two triggers a false alert (specificity 0.41 to 0.48 per image; 0.58 per patient on DeepDRiD) |
| Multiple retinal diseases (fundus) | Mean AUROC 0.846 on RFMiD (28 diseases), 0.848 on ODIR | Rare diseases have too few cases for a decision threshold |
| Glaucoma (fundus) | AUROC 0.849 [0.818; 0.880] on ODIR; 0.828 [0.770; 0.886] on PAPILA | The decision threshold does not transfer to another cohort (PAPILA differs in camera, population and glaucoma definition; sensitivity 0.29) |
| Melanoma (dermoscopy) | AUROC 0.947 [0.930; 0.962] on DERM12345 (Turkey); sensitivity 0.92, specificity 0.80 | Lower on screening-type data (ISIC 2020, AUROC 0.811); does not work on phone photographs (cancer AUROC 0.594 on PAD-UFES-20, against 0.924 for a classifier trained on those photos), nor on clinical photographs (DDI: AUROC 0.583, close to chance for every skin type); dermoscopy on very dark skin not yet evaluated |
| Image quality (fundus) | Flags 67% of the images that graders could not read (DDR) | 17% of readable images also trigger a warning |

**What does not transfer well:** decision thresholds. A threshold chosen on one dataset often
gives a different sensitivity on another camera or population. This is the main reason why
working with a clinical partner matters: thresholds must be checked, and if needed set again,
on the partner's own images.

Prediction runs on an ordinary laptop without a graphics card: about half a second per image
after a start-up of about ten seconds (Intel Core i9 laptop processor, 32 GB of memory).

## What we bring to a collaboration

- A written analysis plan, agreed with the clinical team before any image is processed.
- The modelling and statistics, on de-identified data, with confidence intervals and a report
  that gives every result and its limitations, including negative ones.
- Experience with external validation, near-duplicate checks and threshold transfer, which
  are the usual weak points of medical-imaging studies.

## What we do not claim

- Visual Health is **not a medical device** and has **no clinical validation**. Its outputs
  are not diagnoses.
- The models are used as they are; their licences (for example CC BY-NC 4.0 for RETFound)
  allow non-commercial research only.
- Results on public datasets do not guarantee results on another hospital's images; that is
  precisely what a collaboration would measure.

## What a collaboration would involve

- **From the clinical team:** de-identified images with their labels (diagnosis, eye, device,
  age band, sex), the clinical interpretation, and the lead on any clinical claim.
- **Data handling:** data stay on a single access-controlled computer, are never uploaded to
  cloud services and are never redistributed. Nothing is transferred before a written
  collaboration agreement approved by both institutions.
- **Outputs:** results are shared with the clinical team before any presentation. Authorship
  and intellectual property are agreed in writing in advance. Results, figures and the full
  method are shared; the analysis code stays with the author.
- **Timeline (indicative):** analysis plan within one week of receiving the data description;
  analysis within four weeks of receiving the data; report two weeks later.

## Contact

Marc Su — Marc.Su@etu.univ-paris1.fr — Université Paris 1 Panthéon-Sorbonne.
A French glossary of the terms used here is in [GLOSSAIRE.md](GLOSSAIRE.md).
