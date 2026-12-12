# TEHI 2026, Paper ID 35: presentation script

About 882 words, roughly 6.5 minutes at a calm pace.

## Slide 1.   (about 17 s)

Good afternoon, everyone. I am Rutaban Jania from Jahangirnagar University. Our paper looks at how one hospital in a federated learning network can quietly poison a shared diagnostic model, and how a risk aware defense can catch it.

## Slide 2.   (about 8 s)

I will go in four parts: the problem, the attack and our defense, what we found, and the takeaways.

## Slide 3.   (about 37 s)

Hospitals rarely have enough data on their own, and privacy rules stop them from pooling records. Federated learning solves this: each hospital trains locally and sends only model updates to a server. But that moves the trust problem to the server. It cannot see what a hospital trained on, so a dishonest participant can send an update designed to damage the model. Classical robust aggregators catch updates that look unusual. A careful attacker simply keeps its update inside the spread of the honest ones.

## Slide 4.   (about 36 s)

We model two attacks that harm the model in opposite clinical directions. In targeted suppression, the attacker relabels every cancer case as negative, so the shared model learns to miss cancer and sensitivity drops. In label inversion, the attacker swaps every label, which pushes the model to call most patients positive, so specificity collapses. Both attackers hide inside a stealth budget z: they scale their update to the median distance plus z robust standard deviations, using distances the server itself publishes.

## Slide 5.   (about 31 s)

We used the open MIMIC-IV Clinical Database Demo. The task is predicting an oncology diagnosis from nine laboratory values in the first 24 hours, plus age and sex. That gives 234 admissions from 99 patients, 21.8 percent positive. Patients are split into training, a small server validation set, and test, and training is divided across six simulated hospitals, two of them malicious. Every result is repeated over 20 seeds.

## Slide 6.   (about 37 s)

This is our Risk Aware Defense, RAD, in one round. On the left, the data splits; hospitals never see the validation or test patients. In the middle, six hospitals train locally, two of them malicious. On the right, the server scores every update with three signals: geometric evidence, a clinical impact score measured on the server's validation set, and the client's history. Each decision is written to a hash chained audit log. That log also publishes distances, which, as we show, helps the attacker.

## Slide 7.   (about 37 s)

The three signals are put on the same scale with a median and MAD score, which a single outlier cannot inflate. The risk is a weighted sum of them. Instead of a single accept or reject decision, RAD uses four tiers: full weight, down weight to 0.3, quarantine, or reject. The cut points are the 70th, 90th and 97th percentiles of risk in attack free runs, on seeds kept separate from evaluation. The weighted geometric median of the updates becomes the new model.

## Slide 8.   (about 30 s)

Before the results, one honest check. On this small cohort, no model separates the classes much better than chance. Even centralized models trained on all the data reach a test AUROC of at most 0.569, and the federated model 0.480. So on real data we measure how attacks shift the balance between sensitivity and specificity, and how well attackers are detected, not protection of a strong model.

## Slide 9.   (about 28 s)

Label inversion did the most visible damage. Without attack, FedAvg specificity was 0.861. Under attack it fell to 0.509. RAD with geometric and historical evidence brought it back to 0.855, and the two sided variant to 0.861, the attack free level. Multi Krum reached 0.832 and the plain geometric median 0.704. Under suppression, the gains were smaller and not significant after correction.

## Slide 10.   (about 28 s)

The most interesting finding is that the best detector depends on the direction of harm. The sensitivity based clinical score detects suppression well, with an AUROC of 0.822, but falls to 0.449 under inversion, below chance. The two sided score shows the reverse: 0.496 against 0.916. Geometry plus history is the only fused score that stays above chance under both attacks: 0.644 and 0.846.

## Slide 11.   (about 33 s)

Three mechanisms explain this. First, direction: inverted models predict most cases positive, which raises sensitivity, so a score that only punishes lost sensitivity rewards the attacker. Second, reference drift: once suppression pulls the global model toward negative, honest updates look harmful. Third, size: with about 12 positive cases on the server, one patient moves sensitivity by about 0.09. So clinical evidence helps only when it measures the same direction of harm the attacker causes.

## Slide 12.   (about 29 s)

Because the real cohort is so small, we repeated the experiment on a synthetic cohort of 2,000 patients, where the model does learn. With four of ten hospitals malicious, suppression cut FedAvg sensitivity to 0.585, while every RAD variant kept it at 0.996 or higher. The audit chain caught every tampering, replay and conflict test, and adding a block costs only 16.8 microseconds per round.

## Slide 13.   (about 41 s)

To sum up. Geometric and historical evidence is the most dependable default, because it does not need to know the direction of harm. A clinical impact score helps only when it matches that direction, so it should be two sided or used as a monitor. Graded tiers and the hash chained log add protection and accountability at almost no cost. Our limits are a 99 patient cohort, no external validation, and four attack types. Next, we want to test this on credentialed, multicenter data. Thank you, I am happy to take questions.
