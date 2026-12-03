# Text, audio, and generation

RustScore 0.4.0 evaluates transcripts, translations, audio waveforms, token probabilities, and model outputs. The formulas, arguments, and executable examples are in the [metric reference](reference.md).

## Text and transcripts

Pair each candidate with the corresponding reference. Word error rate uses whitespace-delimited words. Character error rate counts Unicode characters, including spaces. A lower error rate is better, and insertions can take it above one. BLEU, chrF, and ROUGE each use their own tokenization and reference rules. [Word error rate](reference/text.md#word_error_rate) · [BLEU](reference/text.md#bleu_score) · [chrF](reference/text.md#chrf_score) · [ROUGE](reference/text.md#rouge_score)

Translation scoring also includes Google BLEU, SacreBLEU, and NIST. SARI evaluates edits to the original text alongside the reference and candidate. Use the same metric and tokenizer across systems, and record the output scale alongside each reported score. [Google BLEU](reference/text.md#google_bleu) · [SARI](reference/text.md#sari) · [SacreBLEU](reference/text.md#sacre_bleu_score) · [NIST](reference/text.md#nist_mt)

Seqeval scores tagged entities, such as named entities with BIO tags. Supply one label sequence per document and choose the scheme when strict tag handling matters. METEOR takes explicit token sequences and accepts stem or synonym data supplied by the caller. [Seqeval](reference/text.md#seqeval) · [METEOR](reference/text.md#meteor)

## Audio

Align the reference and prediction on the same time grid and use matching amplitude units. The final axis of an audio waveform is time. The source-aggregated score takes a source axis immediately before time, and the complex score stores real and imaginary components on the final axis. STOI uses the input sampling rate `fs` and computes classical intelligibility. [SNR](reference/audio.md#signal_noise_ratio) · [SI-SDR](reference/audio.md#scale_invariant_signal_distortion_ratio) · [STOI](reference/audio.md#short_time_objective_intelligibility)

## Generation and model outputs

Perplexity takes target token IDs and logits for the corresponding predictions. Mask padding with `ignore_index`. Pass@k takes counts from your evaluation run, one passed count and attempt count per task. Distinct-n takes generated texts directly. [Perplexity](reference/generation.md#perplexity) · [Pass@k](reference/generation.md#pass_at_k) · [Distinct-n](reference/generation.md#distinct_n)

BERTScore and CLIP scores take features from an existing model pipeline. Pin the checkpoint, hidden or projection layer, preprocessing, and tokenization. Keep those settings constant across runs. [BERTScore](reference/generation.md#bertscore_from_embeddings) · [CLIPScore](reference/multimodal.md#clip_score_from_embeddings) · [CLIP-IQA](reference/multimodal.md#clip_iqa_from_embeddings)
