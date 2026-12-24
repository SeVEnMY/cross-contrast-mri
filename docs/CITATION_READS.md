# Citation reads

Status of the citations that `paper/main.tex` marked with the red dagger
(`\nrf`, "not read in full") as of 2026-12-17 (first pass 2026-12-15). A citation loses its dagger once
the paper's methods and results were read against the sentence that cites it.

## Read in full (dagger removed, 26 on 2026-12-15, 7 more on 2026-12-17)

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
| maes1997 | publisher PDF (IEEE Xplore, NYU access) | yes: MI proposed as the matching criterion for multimodality (CT/MR/PET) rigid registration |
| viola1997 | publisher PDF (IJCV, NYU access) | yes: alignment by maximising MI, incl. MR-MR registration |
| pluim2003 | publisher PDF (IEEE Xplore, NYU access) | yes: survey; MI became the most investigated measure for medical image registration. It also describes Studholme's normalised MI as less sensitive to overlap (supports the studholme1999 sentence second-hand) |
| mattes2003 | publisher PDF (IEEE Xplore, NYU access) | yes: MI with B-spline Parzen-window joint histogram (50 bins), closed-form gradient, multiresolution, rigid stage before deformable; the formulation behind SimpleITK's Mattes MI metric |
| sled1998 | publisher PDF (IEEE Xplore, NYU access) | yes: N3 models nonuniformity as a smooth multiplicative field (v = u f + n) |
| field2007 | publisher PDF (JRSS-B via EBSCO, NYU access) | yes: the cluster bootstrap (resampling whole clusters) gives consistent variance estimates as the number of clusters grows, under both the random-effect and the transformation model; their simulations show it underestimates with 5 or 15 clusters, far fewer than our 58 / 116 subjects |
| oliveira2026ohana | publisher PDF (IEEE Xplore, CBMS 2026, NYU access) | yes, both sentences: synthetic motion / aliasing / susceptibility / noise artifacts and a four-contrast correction network (MC2-Net extension) in a federated setting |

## Added on 2026-12-23 (revision of the correction part)

| Key | Version read | Citing claim holds? |
|---|---|---|
| joyce2017 | CORE copy of the paper, through a fetch tool's account of the full text, not the text itself | yes: one source volume rotated and shifted about all axes; the spatial transformer acts within each 2D slice |
| song2026agi | full text (read before this pass) | yes: in-plane offsets, random shifts of up to 3 pixels on IXI |
| ma2026mscnet | preprint, most pages | yes: restores a degraded prostate sequence with help from the other contrasts |
| simonovsky2016 | full text | yes: CNN similarity trained on aligned and misaligned T1-T2 patches of IXI, better than mutual information in deformable registration |
| chartsias2021 | arXiv version 5, most pages | yes: learned weights for candidate slice pairs, trained with the segmentation |
| kim1999 | CORE copy of the published paper, through a fetch tool's account of the full text | yes: every EPI slice of the series is registered on its own into the anatomical volume (rigid, 6 parameters), with mutual information as the criterion |
| zhang2018lpips | arXiv 1801.03924v2, all pages except part of the related work and the dataset section | yes: defines LPIPS, with AlexNet as one of the backbones |

## Still not read in full (dagger kept, 2)


studholme1999 (Pattern Recognition 32(1)) and efron1993 (book). No lawful free
full text was found, and the 2026-12-17 batch of NYU PDFs did not include them.
Their records agree with the citing sentences; pluim2003, now read, describes
studholme1999's normalised MI as less sensitive to overlap. The dagger after
`\cite{efron1993,field2007}` marks the group because efron1993 is unread;
field2007 itself has been read.

The user could not obtain either PDF (2026-12-17). Both stay cited as they are; the dagger macro prints nothing in the submitted version, and this file keeps the record that the two were checked only against their records.
