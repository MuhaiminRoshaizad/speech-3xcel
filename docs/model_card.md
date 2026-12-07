# Model card: Speech3xcel stuttering event detector

This card follows the structure of Mitchell et al. (2019), "Model Cards for Model Reporting". The model hasn't been trained yet. The sections on training and results will be filled in after Phases 3 and 4.

## Model details

- What it is: a small convolutional network (about 0.3 million parameters) that takes a 3-second, 64-band log-mel spectrogram and outputs a probability for each of five event types: block, prolongation, sound repetition, word repetition and interjection.
- How it's trained: distilled from a wav2vec 2.0 Base teacher fine-tuned on SEP-28k, then quantised to int8 for LiteRT.
- Developer: Muhaimin Roshaizad, as part of the Speech3xcel project.

## Intended use

- Counting likely stuttering moments in a user's own practice recordings, so the app can estimate %SS and show where events may have happened.
- For adults (18+) speaking English, running on their own phone.

## Out of scope

- Diagnosing stuttering or any other condition.
- Making clinical decisions, or judging treatment outcomes without a clinician.
- Children, other languages, cluttering and acquired (neurogenic) stuttering.
- Any commercial use (see Licence).

## Training data

- SEP-28k (Lea et al., 2021): 3-second clips from podcasts by people who stutter, each labelled by three trained, non-clinician annotators.
- Split: SEP-28k-E (Bayerl et al., 2022), speaker-independent. No speaker appears in more than one of train, dev and test.
- Labels: an event counts as present when at least 2 of the 3 annotators heard it. Clips where at least 2 annotators marked music, no speech, unsure or difficult to understand are removed.
- Missing audio: two of the eight podcasts are no longer available online, so the clip counts are smaller than the published dataset. Exact counts are in [CHANGES.md](CHANGES.md).

## Evaluation

The model will be evaluated per event type, on the SEP-28k-E test split, and on recordings made with the app on a phone by the developer and a small number of volunteers who stutter. The targets: any-stuttering F1 of at least 0.70 for the int8 model, a macro F1 gap of at most 0.05 between the distilled model and its teacher, block F1 of at least 0.40, %SS within ±2 of a hand count on average, and speaking rate within 15% mean absolute error. Every result will be reported as measured, whether or not it meets its target, and the app's About page will show the same numbers.

## Limitations

- Blocks are hard. A silent block looks like an ordinary pause in the audio, and published detectors score below 0.5 F1 on blocks in several studies.
- Timing is approximate. Events are built from 3-second windows with a 1.5-second hop, so start and end times are only accurate to about 1.5 seconds.
- Podcast audio isn't phone audio. Training data comes from podcast recordings. Augmentation narrows the gap, but the phone evaluation is what counts.
- Label noise. Annotators heard short clips without the surrounding conversation, and they agree less on blocks than on repetitions.
- Speaker range. SEP-28k is dominated by a few podcast hosts, and the training split uses only four speakers.

## Ethical considerations

Stuttering is health information, and voice recordings are personal data. The model runs only on the phone, and no audio or results leave it. By default the app deletes recordings after a retention period and keeps only the measurements. It describes what was measured without praising or blaming the user, and users decide their own progress through practice steps.

## Licence

The model is trained on SEP-28k, which is licensed under Creative Commons Attribution-NonCommercial 4.0 (CC BY-NC 4.0). The trained weights, and any build of the app that includes them, may be used for non-commercial purposes only. The original podcast audio remains under its owners' copyright and isn't distributed with this project.

## Citations

- Lea, C., Mitra, V., Joshi, A., Kajarekar, S., & Bigham, J. P. (2021). SEP-28k: A dataset for stuttering event detection from podcasts with people who stutter. *ICASSP 2021*, 6798-6802.
- Bayerl, S. P., Wolff von Gudenberg, A., Hönig, F., Nöth, E., & Riedhammer, K. (2022). The influence of dataset partitioning on dysfluency detection systems. *Text, Speech, and Dialogue*, 423-436.
- Mitchell, M., et al. (2019). Model cards for model reporting. *FAT\* 2019*, 220-229.
