# Visual Health — summary for research partners

*Status on 22 December 2026. Research prototype by Marc Su (M2 MMMEF, Université Paris 1
Panthéon-Sorbonne). Not a medical device, no clinical validation, non-commercial use only.*

## In one sentence

Visual Health evaluates existing medical-imaging foundation models, kept frozen, on screening
tasks from retinal and skin images, with analysis plans fixed before any computation and
external validation on datasets not used to train the classifier (43 IDRiD images shared with
the training set were found afterwards and removed), checked against the foundation models'
documented pre-training data.

## The approach

- **No new large model is trained.** Images go through a publicly available foundation model
  (RETFound or RETFound-Green for fundus photographs, PanDerm for dermoscopy). A small linear
  classifier is trained on top of the image representations. This needs little computing
  power, but it is not more accurate: on Jichi, a conventional network fully retrained on public
  data ranked patients better (AUROC 0.906 vs 0.803), and adapting it with 50 local patients took
  7 minutes on a laptop without a graphics card.
- **Plans fixed before computation.** For each question, the analysis plan and its success
  criterion are written and time-stamped before any result is seen, and approved by the
  supervisor. Two exceptions: the three glaucoma plans of 8 December (threshold re-set on
  PAPILA, HYGD, Chákṣu) were fixed by the author alone and accepted by the supervisor the next
  day; since 9 December, short analyses on public data only need a plan committed before
  computation. Each confirmation is run once; nothing is tuned after reading the results, with one
  exception: the lesion map v2 is served although it missed its non-inferiority margin on TJDR
  by 0.003, a decision taken after reading the result.
- **Three separate safeguards.** (1) *Splitting*: training and test are split by patient where
  a patient identifier exists; otherwise near-duplicate images are grouped before the split.
  (2) *Uncertainty*: 95% confidence intervals use a bootstrap that resamples patients (or
  images when no identifier exists), so correlated eyes count once. (3) *Independence*: each
  external dataset is checked against the foundation model's pre-training data; when the
  model's authors evaluated on it themselves, this is declared.
- **Leakage checks.** Near-duplicate images are detected and grouped before any split, and
  external datasets are checked against the models' pre-training data.

## What we have measured

All results come from public datasets. Each line gives its **evidence status**:
*development* (used to choose models or thresholds), *internal test* (held-out part of the
same cohort), *external, exposed* (another cohort, but seen during the foundation model's
pre-training or earlier tuning), *external, independent* (another cohort, provenance checked).
The unit (image, eye, exam = patient) and the number analysed are given for each figure.

| Task | Result | Evidence status (unit, n) | Main limitation |
|---|---|---|---|
| Diabetic retinopathy screening (fundus) | Detects 83% (Messidor-2), 95% (IDRiD) and 95% (DeepDRiD) of retinopathy cases, but only 62% on FDR26 (Morocco, 7 Dec.) and 76% on Jichi (Japan, 17 Dec.; 94% of advanced cases) | External (images: 1,744 / 473 / 2,000 / 2,999 / 5,384). Messidor-2, DeepDRiD, FDR26 and Jichi are independent of the training data; IDRiD is external: 473 images after removing 43 shared with the training set, results unchanged, same city and camera model as the RFMiD training set. The re-set threshold is a local adaptation, tested on separate patients of the same site | The threshold did not transfer to Morocco (sensitivity 0.62 [0.60; 0.64], specificity 0.82). Re-set on half of the Moroccan patients, it held on the other half (sensitivity 0.87 [0.85; 0.89], specificity 0.37); about 100 annotated patients were enough. It did not meet the target in Japan either (sensitivity 0.76 [0.73; 0.78], specificity 0.67). Elsewhere, about one image without retinopathy in two triggers a false alert (specificity 0.41 to 0.49 per image). Per 100 exams, deciding per patient (two eyes): 68 alerts and 9 missed cases on Messidor-2 (874 exams), 76 alerts and 5.6 missed on DeepDRiD (500 exams); these depend on each dataset's high prevalence (48% and 67%) |
| Multiple retinal diseases (fundus) | Mean AUROC 0.846 on RFMiD (27 diseases scored out of 28; one is absent from the test set), 0.848 on ODIR | Internal test (images: RFMiD official test, 640; ODIR hold-out, formed after early explorations) | Not an external confirmation; rare diseases have too few cases for a decision threshold |
| Glaucoma (fundus) | AUROC 0.849 [0.818; 0.880] on ODIR; 0.828 [0.770; 0.886] on PAPILA; **0.764 [0.711; 0.813] on HYGD (Israel, 747 images), below our 0.80 criterion; 0.650 [0.604; 0.694] on Chákṣu (India, 1,345 images, expert opinion on the photo)** | External, independent for RETFound (eyes; PAPILA was a test set in RETFound's own article) | The decision threshold does not transfer to another cohort (PAPILA differs in camera, population and glaucoma definition; sensitivity 0.29). Re-set on the site's own patients, sensitivity is 0.87 (PAPILA) and 0.90 (HYGD), but specificity only 0.44 and 0.36. A head trained on four datasets did no better on Chákṣu (0.650 [0.612; 0.695]) and was not adopted |
| Melanoma (dermoscopy) | AUROC 0.947 [0.930; 0.962] on DERM12345 (Turkey); sensitivity 0.92, specificity 0.80 | External (images) | Lower on screening-type data (ISIC 2020, AUROC 0.811); does not work on phone photographs (cancer AUROC 0.594 on PAD-UFES-20, against 0.924 for a classifier trained on those photos), nor on clinical photographs (DDI: AUROC 0.583, close to chance for every skin type; both datasets were used by PanDerm's authors for evaluation); dermoscopy on very dark skin not yet evaluated |
| Lesion localisation (fundus) | **Version 2, shown by the tool since 10 Dec.**: separates moderate or worse retinopathy from healthy eyes with an AUROC of 0.870 [0.854; 0.887] on FDR26 (Morocco, 11 Dec.; version 1: 0.851, paired difference +0.019 [+0.009; +0.028]). It does not see mild retinopathy and colours nothing on 31% of moderate or worse cases, so **a map without colour does not mean a healthy eye**. Version 1, for pixel-level localisation: pixel AUROC 0.835 on TJDR (China, Tongji hospital) against 0.741 for the occlusion map; 0.859 against 0.657 on IDRiD test; 0.855 against 0.673 on DDR | FDR26: external, independent (images, 2,999). TJDR: external, independent (images with lesions, 104). IDRiD test: internal test, blind for RETFound-Green (27). DDR: external, exposed, as DDR was in RETFound-Green's pre-training (757) | Shows where lesions probably are, not what drives the score; microaneurysms not settled on TJDR (+0.06 [-0.02; +0.14]); localises but does not detect: on healthy images (Messidor-2, 9 Dec.), half still show at least one cell at probability 0.5 or more, and the map's score separates healthy images from moderate or worse retinopathy with an AUROC of 0.813 [0.784; 0.839], lower bound below our 0.80 criterion. Since 10 Dec., the tool uses a second version also trained on 134 healthy retinas, colouring a cell only above a fixed floor and only when the screening classifier is positive: AUROC 0.894 [0.874; 0.912] on DeepDRiD (healthy against moderate or worse), pixel AUROC 0.821 against 0.835 on TJDR (non-inferiority limit missed by 0.003; served by a decision taken after reading the result); on DeepDRiD, 26% of healthy images still show a coloured cell, against 90% of moderate or worse retinopathy; not a contour segmentation |
| Image quality (fundus) | Flags 67% of the images that graders could not read (DDR) | External (images) | 17% of readable images also trigger a warning |

**What does not transfer well:** decision thresholds. A threshold chosen on one dataset often
gives a different sensitivity on another camera or population. This is the main reason why
working with a clinical partner matters: thresholds must be checked, and if needed set again,
on the partner's own images.

Prediction runs on an ordinary laptop without a graphics card: about half a second per image
after a start-up of about ten seconds (Intel Core i9 laptop processor, 32 GB of memory).

## Skin images: dermoscopy only

Since 2 December 2026, the skin model is restricted to **dermoscopy images** (taken with a
dermatoscope, including one clipped onto a phone). Four analyses on ordinary photographs
(phone and clinical pictures, very dark skin, classifiers trained on one or several photo
sources) showed that the model is not reliable on them, and that a decision threshold set on
one photo source does not carry over to another.

- **The user must declare dermoscopy.** The software cannot tell an ordinary skin photograph
  from a dermoscopy image by itself (an image-type checker sent 91% of photographs taken
  without a dermatoscope to dermoscopy). The skin model therefore refuses to give a score
  unless the user states that the image was taken with a dermatoscope.
- **The decision threshold is frozen.** It was chosen once on the ISIC 2019 validation set
  and is not changed afterwards. It can only be adjusted for a new site through a written
  plan, on that site's own images, and the new value is then frozen again.
- **What this means for a collaboration:** a partner site would use a dermatoscope (a
  phone-mounted one costs a few tens to a few hundred euros). Dermoscopy on very dark skin has
  not been evaluated, because no public dataset allows it; a partner's images would be the
  first test. Ordinary photographs would only be studied again with new data and a new plan.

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
- **No advantage over a conventional model.** On Jichi (1,370 patients, 20 Dec.), a ConvNeXt-Tiny
  retrained on EyePACS ranked patients better than our screening head (AUROC 0.906 vs 0.803,
  difference −0.103 [−0.127; −0.081]) and gave fewer false alerts at the same sensitivity (22 vs 38
  per 100 exams). Our specificity is also well below the published figures of authorised products
  (measured in other populations).

## What a collaboration would involve

- **From the clinical team:** de-identified images with their labels (diagnosis, eye, device,
  age band, sex), the clinical interpretation, and the lead on any clinical claim. For skin,
  images must be dermoscopy images, with the dermatoscope model and the patient's skin type
  when available.
- **Site calibration (optional):** with at least 50 annotated patients from the site (200 advised),
  `scripts/recaler_site.py` fits a two-parameter recalibration so that the screening score reads as a
  probability on that site; decisions and threshold are unchanged. Measured: calibration error (ECE)
  below 0.05 on DeepDRiD, IDRiD and Jichi, not on Messidor-2 (0.075); to be confirmed on the site.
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
