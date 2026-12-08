# Changes from the specification

This log covers every place where the build differs from my original project plan, and why. The plan isn't published; section and table numbers below point into it. Where the two disagree, this file is the current version.

## 2026-12-07

### FluencyBank dropped as a test set

Plan sections: 1.5, 2.6.1, 3.4.2 (Table 3.5), 3.7.2 (Table 3.22), 3.8

FluencyBank audio is password-protected and limited to members of the FluencyBank consortium. Students can't apply on their own; a faculty advisor has to request access and take responsibility for the data. I don't have a supervisor on this project, so I can't use it.

- The FluencyBank labels (`fluencybank_labels.csv`) are kept, but no audio is downloaded.
- The cross-dataset test in Table 3.22 ("Any-stuttering F1 on FluencyBank, drop ≤ 0.10") is replaced by the same measure on the phone-recorded evaluation set from 3.4.3. That set was already planned and is closer to how the app is used: phone microphone, the app's own tasks, speakers the model never heard.
- Limitation: there's no second public dataset to compare against, and the phone set is small (the developer plus five to eight volunteers). The cross-dataset result will be less precise than planned and will be reported that way.

### Replacement URLs for dead podcast links

Plan sections: 3.4.2, 3.8 (first risk)

On 7 December 2026, 343 of the 385 SEP-28k episodes downloaded. The missing ones:

| Podcast | Episodes | Cause | Outcome |
|---|---|---|---|
| Stuttering is Cool | 85 | Links went through Google's feedproxy, which has shut down | 75 recovered from the publisher's own server, 10 rejected by the checks |
| Strong Voices | 35 | SoundCloud account deleted | Lost |
| I Stutter So What | 5 | Podcast's own server is down | Lost |
| My Stuttering Life | 2 of 40 | Files removed, and missing from the current feed | Lost |

For Stuttering is Cool, the podcast's current feed and server still serve the same file names, and every file was last modified between 2016 and 2020. Replacement URLs are only taken from the publisher's own feed or server. I don't use mirrors or archives. Each one is checked before it's used (method in [ml/data/README.md](../ml/data/README.md)), and the evidence for every URL is in `ml/data/url_overrides.csv`. Across the show, the clips labelled as silence are quietest at offset 0 and get louder as the audio is shifted either way, so the recovered files line up with the labels. The 10 rejected episodes either end slightly before their last labelled clip or have a no-speech clip that isn't among their quietest.

Clips recovered from Stuttering is Cool, before filtering: 2,308 train, 521 dev, 784 test.

Only the train clips are used. The timing checks hold for the show as a whole, and I listened to 8 labelled clips from 8 episodes and heard every event where the labels put it. None of that can clear each episode on its own, though, and one misaligned episode in dev or test would make the reported results wrong without anyone noticing. In train it would only add a little label noise. So the dev and test clips from replacement episodes are dropped, not moved, which keeps the speaker split intact.

Clips left after filtering, against the published SEP-28k-E split:

| Split | Published | Usable | Share |
|---|---|---|---|
| train | 15,213 | 14,071 | 92% |
| dev | 6,402 | 3,910 | 61% |
| test | 6,562 | 4,010 | 61% |

Dev and test take most of the loss: Strong Voices and I Stutter So What were only in those splits, and the replacement audio stays out of them. Dev keeps 136 speakers and test 142, and none of them appear in train.

### Labels and filtering use 2-of-3 votes

Plan sections: 3.4.2

3.4.2 says a label counts as present when "a majority of annotators" marked it. With three annotators, that means 2 or more. The same threshold applies to dropping clips: a clip is removed when 2 or more annotators marked it as Music, NoSpeech, Unsure or DifficultToUnderstand. Removing on a single vote would throw away a lot more data for little gain in label quality.

### AI Edge Torch is now litert-torch

Plan sections: 2.8.1, 3.5.11, 3.6.2 (Table 3.19)

Google renamed the PyTorch to LiteRT converter. The old `ai-edge-torch` package stopped at 0.7.2 (January 2026) and gets no more updates. The student model will be converted with `litert-torch` (`import litert_torch`), on Kaggle or Colab.

### LiteRT CompiledModel API instead of the Interpreter

Plan sections: 2.8.1, 3.5.5, 3.6.2

LiteRT 2.x recommends the `CompiledModel` API. The older `Interpreter` API is kept only for backward compatibility. The Kotlin plugin will use `CompiledModel` from `com.google.ai.edge.litert:litert` 2.4.x, which needs Android 7 (API 24) or later. That's still well below the app's minimum of Android 10 (NFR10).

### Repository layout

Plan sections: 3.6.3

The plan puts the Flutter app in `app/` and the Python code in `ml/`. I've kept the Flutter project at the repository root instead, the same as my other Flutter apps, with `ml/` and `docs/` next to `lib/`. Flutter ignores `ml/` because it holds no Dart, and the exported model still lives in the same repository as the app code that loads it. Inside `ml/data/`, the scripts are split into download, verification, clip extraction and split building, so each step can be re-run on its own.

### Dark mode

Plan sections: 3.5.4

The wireframes only show a light theme. The app will have light and dark themes that follow the system setting, with a calm, low-contrast palette in both, to fit the neutral tone in NFR9.

### Gaps filled in the syllable nuclei pseudocode

Plan sections: 3.5.10 (Algorithm 3.2)

The pseudocode never sets `last_peak_value`, so its "same syllable, higher peak" branch can't work as written. `ml/rate/nuclei.py` uses it to hold the intensity of the current nucleus, updated whenever a nucleus is added or moved. That branch also checks voicing now, so an unvoiced sound like "s" can never take a nucleus's place, and it does nothing before the first nucleus is found. The voicing check uses a normalised autocorrelation over 40 ms, with pitch searched between 75 and 500 Hz and a threshold of 0.45, the default in Praat. Speaking rate is syllables divided by the time from the first to the last frame above the intensity floor, so only leading and trailing silence is trimmed. All thresholds are starting values until they're tuned on my own hand counts.

### Teacher training details the plan leaves open

Plan sections: 3.5.11 (Table 3.14)

The teacher code is in `ml/teacher/`. A few settings aren't in Table 3.14, so I picked them:

- The loss weight for each event type is its negatives divided by its positives in the train split, passed to PyTorch as `pos_weight`. On the current split that's 3.2 for interjections and between 7.8 and 11.5 for the other four types.
- The convolutional front end of wav2vec 2.0 stays frozen and the Transformer layers train. That leaves 90.2M of the 94.4M parameters trainable.
- Training stops after 3 epochs without a better dev macro F1. While training, the best checkpoint is picked at a fixed 0.5 threshold. The per-type thresholds are tuned afterwards on the saved dev probabilities, and the test split isn't read at all.
- Each clip is normalised to zero mean and unit variance, as the base model's preprocessor does, and clips a little short of 3 seconds are padded with silence at the end.

### What counts as overlapping in the %SS estimate

Plan sections: 3.5.10 (Algorithm 3.3)

The pseudocode merges overlapping events of different types into one stuttering moment but doesn't say what overlapping means. In `ml/eval/events.py` two events overlap when one starts before the other ends. Events that only touch, where one ends at the exact time the next starts, count as two moments, because the windows behind them share no audio. A chain of overlapping events is one moment, even when its first and last events don't overlap each other.

### No outside participants

Plan sections: 3.4.1, 3.4.3, 3.7.3, 3.7.5, Appendices A to D

I'm building this alone, without a speech-language pathologist, volunteers or a second labeller, so every part of the plan that needed other people changes:

- SLP review (3.4.1): the plan's own fallback applies. The lesson content and feedback wording are checked against the published Camperdown Program descriptions (O'Brian et al., 2003; Erickson et al., 2016).
- Evaluation recordings (3.4.3): I'm the only speaker. To keep tuning and testing apart, the syllable counter and thresholds are tuned on my earliest recording sessions and tested on sessions recorded later, on different days. The check-ins from the single-case study (3.7.4) also feed the agreement study in 3.7.3.
- Second labeller (3.4.3): replaced by re-labelling a random 20% of my recordings myself, at least two weeks after the first pass and without looking at the first labels. That shows how consistent my own labels are. It says nothing about how closely a second person would agree with them.
- Usability (3.7.5): if people I know can try the app, they follow the Appendix D script and fill in the SUS. If not, I run a heuristic evaluation against Nielsen's ten usability heuristics and report it as a single-evaluator check.

The consent form and interview guide in Appendices A and B go unused.

The main limitation is that every phone-audio result comes from one speaker, and that speaker is also the developer. The SEP-28k test split is still speaker independent, but the phone results can't show how the app handles other voices, accents or stuttering patterns, and the report will say so.

### Student features and training details the plan leaves open

Plan sections: 3.5.9, 3.5.11 (Table 3.15)

The student code is in `ml/student/`. The plan fixes the 64 mel bands, the 25 ms window and the 10 ms hop. The rest I chose, and wrote out in numpy in `ml/student/features.py`, because the phone's Kotlin code has to match it to within 1e-3 (UT1):

- A periodic Hann window, zero-padded to a 512-point FFT, then the power spectrum.
- 64 triangular mel filters on the HTK mel scale from 0 to 8 kHz, peaking at 1 with no area normalisation. Then the natural log with a floor of 1e-6, so silence stays finite.
- Frame t starts at sample 160t and the end of the clip is padded with zeros, so a 3 s clip gives exactly the 300 frames Table 3.15 expects.
- Each clip's log-mel is normalised to zero mean and unit variance inside the model. A change in microphone gain only adds a constant to log-mel, so the prediction doesn't depend on how loud the recording is.

Training uses Adam at a learning rate of 1e-3, batches of 64, and up to 40 epochs. It stops after five epochs without a better dev macro F1. The label part of the loss carries the same class weights as the teacher's. SpecAugment masks up to two bands of up to 8 mel bins and two stretches of up to 20 frames (0.2 s), filled with the clip's mean level. The student has 307,526 parameters, close to the 0.3 million in Table 3.15.

### The teacher trains in full precision

Plan sections: 3.5.11 (Table 3.14)

The teacher now trains on my home PC's GTX 1660 Super instead of a Kaggle GPU. The training and export scripts used to run in half precision (float16) on any GPU. On the 1660 that made the loss NaN from the first batch of a 64-clip test run, and every dev F1 came out as 0. GTX 16-series cards are known to produce NaNs in float16, so both scripts now run in float32 on every device. Rerun in float32, the same test gave a finite loss of 1.31. Float32 takes more GPU memory, so the full run may need a batch smaller than 16. The move from a cloud GPU to the home PC (3.6.1, Table 3.18) gets its own entry once the full run has finished.
