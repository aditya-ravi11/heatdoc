# Excluded from the gold set — do not transcribe

`bhubaneswar_heat_wave_action_plan_2025` p61 is a scanned **handwritten
attendance sheet** from a preparatory meeting: names, designations, mobile
numbers, and signatures, filled in by hand on a printed form.

Two independent reasons it does not belong in this set:

1. **Personal data.** The page carries the mobile numbers of fifteen named
   individuals. Transcribing them would copy that into the repository and into
   anything derived from it. Not done.
2. **It is handwriting.** The corrector was trained on printed-text OCR noise.
   Handwriting recognition is a different task, and a CER computed over it would
   not describe the system being evaluated.

The selector cannot detect either condition: the printed header is ordinary
English, so the stopword and repetition filters both pass it. A human check of
the rendered pages is still required before transcription begins.

## Wider issue worth a decision

This page is in `data/index` like any other, so its contents can be retrieved
and quoted in an answer. If the application is demonstrated to anyone outside
your course, consider excluding pages of this kind from ingestion, or
restricting the corpus to the published guidance documents.
