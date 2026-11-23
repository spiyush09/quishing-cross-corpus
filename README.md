# Can a Computer Spot a Dangerous QR Code Just by Looking at It?

This repository holds the code and data for our research paper:

**"Do Image-Based Quishing Detectors Learn Phishing or Dataset Artifacts? A Cross-Corpus Evaluation on Real URL Data"**

Piyush Kumar and Mohammad Altaf, PIET-MCA, Parul University, Vadodara, India

---

## The problem

Scammers now hide dangerous website links inside QR codes. You scan the code, and it takes you to a fake website that tries to steal your password or money. This is called **quishing** (QR + phishing).

Because the link is hidden inside a picture, you can't read it before you scan, and normal email filters don't check it.

## What other researchers tried

Some researchers built computer programs that look at the QR code picture and decide "safe" or "dangerous" **without reading the link inside**. They reported that these programs were right about 9 times out of 10.

But there was a catch. Each team tested its program only on QR codes taken from the **same collection** it had learned from. Nobody checked whether the programs still worked on QR codes from somewhere else.

## Our question

**Do these programs really recognise dangerous QR codes, or have they just memorised habits of the one collection they learned from?**

## What we did

1. **Collected real website links.** We took 18,000 real links (half safe, half dangerous) from three public collections that other researchers had published. We also used the QR code collection from the original 2025 study on this topic.
2. **Turned every link into a QR code picture.**
3. **Trained two programs** to tell safe QR codes from dangerous ones, using only the pictures.
4. **Tested them in four ways:**
   - on QR codes from the same collection they learned from
   - on QR codes from a **different** collection
   - on QR codes drawn with different settings (size, border, and so on)
   - on blurry, rotated, noisy or compressed pictures, like a real phone photo

We never opened any of the dangerous links. They were only used as text.

## What we found

- **On the same collection, the programs looked great**, matching what earlier papers reported.
- **On a different collection, they failed completely.** They did worse than flipping a coin, often calling safe codes dangerous and dangerous codes safe.
- **They weren't really detecting danger. They were measuring two simple things:**
  - **How long the link is.** A longer link makes a bigger, busier QR code. In some collections the dangerous links happen to be longer; in others, the safe links are longer. So the programs' "rule" worked in one collection and backfired in another.
  - **How the link starts**, such as `https://www.` QR codes always store the start of the link in the same corner, so the programs learned to look there.
- **The original 2025 collection has the same problem.** Its dangerous links are about twice as long as its safe links.
- **Small changes broke the programs.** Drawing the same links with different QR settings, a tiny blur, or a slight 2-degree tilt was enough to make them fail.

## Why it matters

A high score in a lab doesn't mean a QR code checker will protect real people. Our paper suggests simple checks that future researchers should run before trusting their results. The most important: **always test on QR codes from a different collection.**

---

## What's in this repository

| Folder or file | What it is |
|---|---|
| `README.md` | This page |
| `PROJECT_GUIDE.md` | A detailed guide to every file, how they connect, and how to rerun everything |
| `code/` | All the programs we wrote to build the data, run the tests, and make the charts and tables |
| `code/data/urls.csv` | The 18,000 links we used, with their labels |
| `code/results/` | The raw results of every test |

## How to run it

You need Python. Step-by-step instructions are in `PROJECT_GUIDE.md` (section 9) and `code/README.md`. Everything runs on a normal laptop or free Google Colab in about 45 minutes.

## ⚠️ Warning

`code/data/urls.csv` contains **real, live phishing links**. They are here for research only. **Do not open them.**

## Where the data comes from

All links come from public research collections, and we thank their authors:

- PhiUSIIL (Prasad and Chandra, 2024)
- Sahingoz et al. (2019)
- ISCX-URL2016 (University of New Brunswick, 2016)
- Phishing.Database (public GitHub project)
- QR code collection by Trad and Chehab (2025)

## AI assistance

The code, experiments, analysis, and first draft of the paper were produced with help from an AI system (Claude, by Anthropic), under the authors' direction. The authors reviewed the work and take responsibility for it.

## Contact

Piyush Kumar: singhpiyush81400@gmail.com
