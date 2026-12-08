# Built splits
`units.tar.xz` holds every split exactly as used for the reported results, including the pages read by real OCR
(built by `kaggle/data/build_data.py`, which takes about 3 hours on a free CPU). Unpack with
`tar -xJf dataset/units.tar.xz -C data`.

Contract and receipt text comes from [CUAD v1](https://www.atticusprojectai.org/cuad) (The Atticus Project) and
[CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (NAVER CLOVA), both CC BY 4.0, converted as
described in the [data card](../docs/data_card.md). Exam sentences from MTSamples are CC0. Case sources are synthetic.
