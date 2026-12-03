# Provenance of files in stimuli/ (internal note, copied 2026-12-02)

- final/ (52 PNGs + filename_mapping.json): from AImultiSelect/public/images (byte-identical to AImultiSelectStats/images).
  Each final image is byte-identical to the candidate named in filename_mapping.json.
- candidates/ (100 PNGs): from AIgenFaces/data/raw/bliss2/images. Generated 2025-10-22.
- generation/image_generator_parallel.py: from AIgenFaces/src/experiments. Calls OpenAI model "gpt-image-1"
  (embedded C2PA content credentials in the PNGs read "GPT-4o" / "OpenAI API"). API key is read from the
  OPENAI_API_KEY environment variable; no key is stored in the file.
- generation/prompts/*.csv: from AIgenFaces/data/prompts/csv_prompts (bliss2_prompt_list = 100 prompts;
  bliss2_prompt_items = age/gender/ethnicity/emotion per prompt; *_summary = counts per factor).

Originals were left untouched.
