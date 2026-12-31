# Provenance and reuse

NovaASR 1.5.0 is an inference implementation and converted English checkpoint. No model update or training occurred for this release.

* The original [FUTO ACFT Whisper Base.en](https://huggingface.co/futo-org/acft-whisper-base.en) weights are Apache 2.0. NovaASR uses a **modified representation** with quantization, packed blocks, shorter position tables and a shared output/input table with sparse corrections. See licenses/LICENSE.ACFT and the conversion notice in the model card.
* Whisper and tokenizer materials originate with OpenAI. Preserve licenses/LICENSE.OpenAI.
* Parts of the pause-segmentation approach were adapted from [whisper.blood](https://github.com/Heman10x-NGU/whisper.blood) by Hemant, licensed under MIT. See licenses/LICENSE.whisper-blood.
* The MP3 decoder in src/minimp3.h retains the original CC0 dedication and contact information.
* The evaluation adapter, launcher and checklist follow [Hugging Face Open ASR](https://github.com/huggingface/open_asr_leaderboard) and its TinyASR runner. See licenses/LICENSE.open-asr for their Apache 2.0 terms. NovaASR performs recognition itself.
* The pre-existing 19,968-weight acoustic coverage estimator in src/student.h comes from an earlier version of the engine. It only estimates coverage for split decisions. The original calibration and training data inventory is incomplete. No claim of independence from benchmark training material is made.

Third-party terms remain in effect. The model card states the checkpoint license. No separate open-source license is granted here for original NovaASR source or binaries. Contact the project owner for reuse permission.
