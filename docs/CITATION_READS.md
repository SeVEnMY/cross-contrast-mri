# Citation reads

Status of the citations that `paper/main.tex` marked with the red dagger
(`\nrf`, "not read in full") as of 2026-12-15. A citation loses its dagger once
the paper's methods and results were read against the sentence that cites it.

## Read in full (dagger removed, 26)

| Key | Version read | Citing claim holds? |
|---|---|---|
| dar2019 | arXiv 1802.01221v1 | yes: pGAN on registered pairs, cGAN on unregistered |
| chartsias2018 | PMC5904017 (accepted manuscript) | yes: modality-invariant latent, co-registered training data |
| sharma2020 | arXiv 1904.12200v3 | yes: multi-input GAN, any subset, zero-imputed missing inputs |
| zhou2020hinet | arXiv 2002.05000v1 | yes: hybrid fusion, paired L1 + adversarial |
| dalmaz2022 | arXiv 2106.16031v3 | yes: transformer, registered and paired training |
| liu2023mmt | arXiv 2204.13738v3 | yes: any subset, random available set per iteration |
| ozbey2023 | arXiv 2207.08208v3 | **no** for "paired training data": SynDiff is unsupervised and trains on unpaired data. Moved to a new clause on unpaired, cycle-consistent variants |
| zhang2025umm | arXiv 2304.05340v2 | yes: unified model, random availability per iteration, supervised |
| havaei2016 | arXiv 1607.05194v1 | yes: segmentation, any subset, random modality dropping |
| dorent2019 | arXiv 1907.11150v1 | yes: segmentation and completion, random subsets in training |
| dayarathna2024 | Monash open-access copy (published version) | yes: review, incl. synthetic MR (§3.2) |
| azad2025 | PolyPublie copy (published version) | yes: review of missing-modality methods incl. synthesis |
| perezgarcia2021 | ar5iv 2003.04696 | yes: TorchIO motion, ghosting, bias field, spike |
| cardoso2022monai | ar5iv 2211.02701 | yes, loosely: the paper names k-space spike and Gaussian noise transforms |
| gudbjartsson1995 | PMC2254141 (accepted manuscript) | yes: Rician magnitude noise |
| kendall2017 | ar5iv 1703.04977 | yes for the Gaussian/Laplace scale. The detached mean is our choice, so the cite now sits after "negative log-likelihood" |
| tanno2021 | arXiv 1907.13418v1 (preprint title differs) | yes: heteroscedastic Gaussian for dMRI super-resolution |
| upadhyay2021 | arXiv 2106.15542v2 | yes: aleatoric GGD scale/shape in image translation |
| wang2019tta | ar5iv 1807.07356 | yes: TTA with flips, outputs mapped back |
| kuleshov2018 | arXiv 1807.00263v1 | yes: isotonic recalibration, separate calibration set advised |
| kong2021reggan | ar5iv 2110.06465 | yes: registration network inside translation |
| xuan2022 | arXiv 2108.05603v3 | yes: spatial alignment network inside reconstruction |
| lowekamp2013 | PMC3874546 | yes: SimpleITK |
| chen2022nafnet | arXiv 2204.04676v4 | yes: width 32 is the paper's default |
| ronneberger2015 | arXiv 1505.04597v1 | yes |
| zamir2022 | arXiv 2111.09881v2 | yes |

## Still not read in full (dagger kept, 9)

No lawful free full text found (OpenAlex, publisher, repositories, web search):
maes1997, viola1997, pluim2003, studholme1999, mattes2003, sled1998,
efron1993 (book), field2007, oliveira2026ohana. Their abstracts agree with the
citing sentences; they need the PDFs (NYU library) before the daggers go.
