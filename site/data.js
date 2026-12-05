window.SUBSTRATE_DATA = {
  "generated_at": "2026-12-05 10:44 UTC",
  "cutoff_date": "2026-06-01",
  "window": {
    "max_length": 4096,
    "stride": 2048
  },
  "corpus": {
    "docs": 40,
    "total_bytes": 528629,
    "domains": {
      "arxiv": 280034,
      "code": 241475,
      "wikipedia": 7120
    },
    "min_date": "2026-06-19"
  },
  "models": [
    {
      "key": "gemma-1-2b",
      "lab": "Google DeepMind",
      "family": "Gemma 1",
      "generation": 1,
      "size_label": "2B",
      "total_params_b": 2.51,
      "active_params_b": 2.51,
      "is_moe": false,
      "release_date": "2024-02-21",
      "base_hf_id": "google/gemma-2b",
      "it_hf_id": "google/gemma-2b-it",
      "bits_per_byte": 0.599817,
      "nats_per_byte": 0.415761,
      "token_ppl": 4.0637,
      "bytes_per_token": 3.3723,
      "domain_bpb": {
        "arxiv": 0.67314,
        "code": 0.51498,
        "wikipedia": 0.593204
      },
      "domain_nats_per_byte": {
        "arxiv": 0.466585,
        "code": 0.356957,
        "wikipedia": 0.411178
      },
      "eci": 76.6,
      "eci_ci_low": 62.95,
      "eci_ci_high": 88.15,
      "eci_source": "epoch_csv"
    },
    {
      "key": "gemma-1-7b",
      "lab": "Google DeepMind",
      "family": "Gemma 1",
      "generation": 1,
      "size_label": "7B",
      "total_params_b": 8.54,
      "active_params_b": 8.54,
      "is_moe": false,
      "release_date": "2024-02-21",
      "base_hf_id": "google/gemma-7b",
      "it_hf_id": "google/gemma-7b-it",
      "bits_per_byte": 0.533279,
      "nats_per_byte": 0.369641,
      "token_ppl": 3.4783,
      "bytes_per_token": 3.3723,
      "domain_bpb": {
        "arxiv": 0.608424,
        "code": 0.445486,
        "wikipedia": 0.555235
      },
      "domain_nats_per_byte": {
        "arxiv": 0.421728,
        "code": 0.308788,
        "wikipedia": 0.38486
      },
      "eci": 103.5,
      "eci_ci_low": 96.35,
      "eci_ci_high": 110.04,
      "eci_source": "epoch_csv"
    },
    {
      "key": "gemma-2-9b",
      "lab": "Google DeepMind",
      "family": "Gemma 2",
      "generation": 2,
      "size_label": "9B",
      "total_params_b": 9.24,
      "active_params_b": 9.24,
      "is_moe": false,
      "release_date": "2024-06-27",
      "base_hf_id": "google/gemma-2-9b",
      "it_hf_id": "google/gemma-2-9b-it",
      "bits_per_byte": 0.522415,
      "nats_per_byte": 0.36211,
      "token_ppl": 3.3911,
      "bytes_per_token": 3.3723,
      "domain_bpb": {
        "arxiv": 0.594799,
        "code": 0.43821,
        "wikipedia": 0.53133
      },
      "domain_nats_per_byte": {
        "arxiv": 0.412283,
        "code": 0.303744,
        "wikipedia": 0.36829
      },
      "eci": 112.51,
      "eci_ci_low": 107.22,
      "eci_ci_high": 117.38,
      "eci_source": "epoch_csv"
    },
    {
      "key": "gemma-2-27b",
      "lab": "Google DeepMind",
      "family": "Gemma 2",
      "generation": 2,
      "size_label": "27B",
      "total_params_b": 27.2,
      "active_params_b": 27.2,
      "is_moe": false,
      "release_date": "2024-06-27",
      "base_hf_id": "google/gemma-2-27b",
      "it_hf_id": "google/gemma-2-27b-it",
      "bits_per_byte": 0.480667,
      "nats_per_byte": 0.333173,
      "token_ppl": 3.0758,
      "bytes_per_token": 3.3723,
      "domain_bpb": {
        "arxiv": 0.551005,
        "code": 0.398521,
        "wikipedia": 0.500218
      },
      "domain_nats_per_byte": {
        "arxiv": 0.381927,
        "code": 0.276234,
        "wikipedia": 0.346725
      },
      "eci": 118.73,
      "eci_ci_low": 114.6,
      "eci_ci_high": 122.35,
      "eci_source": "epoch_csv"
    },
    {
      "key": "gemma-2-2b",
      "lab": "Google DeepMind",
      "family": "Gemma 2",
      "generation": 2,
      "size_label": "2B",
      "total_params_b": 2.61,
      "active_params_b": 2.61,
      "is_moe": false,
      "release_date": "2024-07-31",
      "base_hf_id": "google/gemma-2-2b",
      "it_hf_id": "google/gemma-2-2b-it",
      "bits_per_byte": 0.602618,
      "nats_per_byte": 0.417703,
      "token_ppl": 4.0904,
      "bytes_per_token": 3.3723,
      "domain_bpb": {
        "arxiv": 0.680715,
        "code": 0.512257,
        "wikipedia": 0.595656
      },
      "domain_nats_per_byte": {
        "arxiv": 0.471835,
        "code": 0.355069,
        "wikipedia": 0.412878
      },
      "eci": 93.0,
      "eci_ci_low": 90.0,
      "eci_ci_high": 96.0,
      "eci_source": "fallback"
    },
    {
      "key": "qwen-2.5-7b",
      "lab": "Alibaba Qwen",
      "family": "Qwen 2.5",
      "generation": 2,
      "size_label": "7B",
      "total_params_b": 7.61,
      "active_params_b": 7.61,
      "is_moe": false,
      "release_date": "2024-09-19",
      "base_hf_id": "Qwen/Qwen2.5-7B",
      "it_hf_id": "Qwen/Qwen2.5-7B-Instruct",
      "bits_per_byte": 0.512598,
      "nats_per_byte": 0.355306,
      "token_ppl": 3.5598,
      "bytes_per_token": 3.5735,
      "domain_bpb": {
        "arxiv": 0.586593,
        "code": 0.42498,
        "wikipedia": 0.573868
      },
      "domain_nats_per_byte": {
        "arxiv": 0.406595,
        "code": 0.294574,
        "wikipedia": 0.397775
      },
      "eci": 108.5,
      "eci_ci_low": 105.0,
      "eci_ci_high": 112.0,
      "eci_source": "fallback"
    },
    {
      "key": "olmo-2-7b",
      "lab": "AllenAI",
      "family": "OLMo 2",
      "generation": 2,
      "size_label": "7B",
      "total_params_b": 7.3,
      "active_params_b": 7.3,
      "is_moe": false,
      "release_date": "2024-11-26",
      "base_hf_id": "allenai/OLMo-2-1124-7B",
      "it_hf_id": "allenai/OLMo-2-1124-7B-Instruct",
      "bits_per_byte": 0.590189,
      "nats_per_byte": 0.409088,
      "token_ppl": 4.4222,
      "bytes_per_token": 3.634,
      "domain_bpb": {
        "arxiv": 0.634731,
        "code": 0.539122,
        "wikipedia": 0.570237
      },
      "domain_nats_per_byte": {
        "arxiv": 0.439962,
        "code": 0.373691,
        "wikipedia": 0.395258
      },
      "eci": 101.5,
      "eci_ci_low": 98.0,
      "eci_ci_high": 105.0,
      "eci_source": "fallback"
    },
    {
      "key": "gemma-3-1b",
      "lab": "Google DeepMind",
      "family": "Gemma 3",
      "generation": 3,
      "size_label": "1B",
      "total_params_b": 1.0,
      "active_params_b": 1.0,
      "is_moe": false,
      "release_date": "2025-03-12",
      "base_hf_id": "google/gemma-3-1b-pt",
      "it_hf_id": "google/gemma-3-1b-it",
      "bits_per_byte": 0.748429,
      "nats_per_byte": 0.518772,
      "token_ppl": 5.734,
      "bytes_per_token": 3.3664,
      "domain_bpb": {
        "arxiv": 0.803391,
        "code": 0.687542,
        "wikipedia": 0.651767
      },
      "domain_nats_per_byte": {
        "arxiv": 0.556868,
        "code": 0.476568,
        "wikipedia": 0.451771
      },
      "eci": 85.0,
      "eci_ci_low": 81.5,
      "eci_ci_high": 88.5,
      "eci_source": "fallback"
    },
    {
      "key": "gemma-3-4b",
      "lab": "Google DeepMind",
      "family": "Gemma 3",
      "generation": 3,
      "size_label": "4B",
      "total_params_b": 4.3,
      "active_params_b": 3.88,
      "is_moe": false,
      "release_date": "2025-03-12",
      "base_hf_id": "google/gemma-3-4b-pt",
      "it_hf_id": "google/gemma-3-4b-it",
      "bits_per_byte": 0.544476,
      "nats_per_byte": 0.377402,
      "token_ppl": 3.5626,
      "bytes_per_token": 3.3664,
      "domain_bpb": {
        "arxiv": 0.612751,
        "code": 0.465122,
        "wikipedia": 0.550478
      },
      "domain_nats_per_byte": {
        "arxiv": 0.424727,
        "code": 0.322398,
        "wikipedia": 0.381563
      },
      "eci": 109.0,
      "eci_ci_low": 106.0,
      "eci_ci_high": 112.0,
      "eci_source": "fallback"
    },
    {
      "key": "gemma-3-12b",
      "lab": "Google DeepMind",
      "family": "Gemma 3",
      "generation": 3,
      "size_label": "12B",
      "total_params_b": 12.2,
      "active_params_b": 11.8,
      "is_moe": false,
      "release_date": "2025-03-12",
      "base_hf_id": "google/gemma-3-12b-pt",
      "it_hf_id": "google/gemma-3-12b-it",
      "bits_per_byte": 0.489779,
      "nats_per_byte": 0.339489,
      "token_ppl": 3.1358,
      "bytes_per_token": 3.3664,
      "domain_bpb": {
        "arxiv": 0.555405,
        "code": 0.413181,
        "wikipedia": 0.506448
      },
      "domain_nats_per_byte": {
        "arxiv": 0.384978,
        "code": 0.286395,
        "wikipedia": 0.351043
      },
      "eci": 121.5,
      "eci_ci_low": 118.5,
      "eci_ci_high": 124.5,
      "eci_source": "fallback"
    },
    {
      "key": "gemma-3-27b",
      "lab": "Google DeepMind",
      "family": "Gemma 3",
      "generation": 3,
      "size_label": "27B",
      "total_params_b": 27.4,
      "active_params_b": 27.0,
      "is_moe": false,
      "release_date": "2025-03-12",
      "base_hf_id": "google/gemma-3-27b-pt",
      "it_hf_id": "google/gemma-3-27b-it",
      "bits_per_byte": 0.468378,
      "nats_per_byte": 0.324655,
      "token_ppl": 2.983,
      "bytes_per_token": 3.3664,
      "domain_bpb": {
        "arxiv": 0.533127,
        "code": 0.392788,
        "wikipedia": 0.485427
      },
      "domain_nats_per_byte": {
        "arxiv": 0.369536,
        "code": 0.27226,
        "wikipedia": 0.336473
      },
      "eci": 127.61,
      "eci_ci_low": 124.65,
      "eci_ci_high": 130.4,
      "eci_source": "epoch_csv"
    },
    {
      "key": "olmo-2-32b",
      "lab": "AllenAI",
      "family": "OLMo 2",
      "generation": 2,
      "size_label": "32B",
      "total_params_b": 32.2,
      "active_params_b": 32.2,
      "is_moe": false,
      "release_date": "2025-03-13",
      "base_hf_id": "allenai/OLMo-2-0325-32B",
      "it_hf_id": "allenai/OLMo-2-0325-32B-Instruct",
      "bits_per_byte": 0.527461,
      "nats_per_byte": 0.365608,
      "token_ppl": 3.7759,
      "bytes_per_token": 3.634,
      "domain_bpb": {
        "arxiv": 0.576195,
        "code": 0.4708,
        "wikipedia": 0.532416
      },
      "domain_nats_per_byte": {
        "arxiv": 0.399388,
        "code": 0.326333,
        "wikipedia": 0.369043
      },
      "eci": 121.0,
      "eci_ci_low": 117.5,
      "eci_ci_high": 124.5,
      "eci_source": "fallback"
    },
    {
      "key": "qwen-3-30b-a3b",
      "lab": "Alibaba Qwen",
      "family": "Qwen 3",
      "generation": 3,
      "size_label": "30B-A3B",
      "total_params_b": 30.5,
      "active_params_b": 3.3,
      "is_moe": true,
      "release_date": "2025-04-29",
      "base_hf_id": "Qwen/Qwen3-30B-A3B-Base",
      "it_hf_id": "Qwen/Qwen3-30B-A3B",
      "bits_per_byte": 0.471517,
      "nats_per_byte": 0.326831,
      "token_ppl": 3.2154,
      "bytes_per_token": 3.5735,
      "domain_bpb": {
        "arxiv": 0.540815,
        "code": 0.3891,
        "wikipedia": 0.541185
      },
      "domain_nats_per_byte": {
        "arxiv": 0.374865,
        "code": 0.269703,
        "wikipedia": 0.375121
      },
      "eci": 134.89,
      "eci_ci_low": 132.07,
      "eci_ci_high": 137.57,
      "eci_source": "epoch_csv"
    },
    {
      "key": "qwen-3-8b",
      "lab": "Alibaba Qwen",
      "family": "Qwen 3",
      "generation": 3,
      "size_label": "8B",
      "total_params_b": 8.19,
      "active_params_b": 8.19,
      "is_moe": false,
      "release_date": "2025-04-29",
      "base_hf_id": "Qwen/Qwen3-8B-Base",
      "it_hf_id": "Qwen/Qwen3-8B",
      "bits_per_byte": 0.490876,
      "nats_per_byte": 0.340249,
      "token_ppl": 3.3733,
      "bytes_per_token": 3.5735,
      "domain_bpb": {
        "arxiv": 0.560374,
        "code": 0.40799,
        "wikipedia": 0.568551
      },
      "domain_nats_per_byte": {
        "arxiv": 0.388422,
        "code": 0.282797,
        "wikipedia": 0.394089
      },
      "eci": 132.2,
      "eci_ci_low": 129.17,
      "eci_ci_high": 135.04,
      "eci_source": "epoch_csv"
    },
    {
      "key": "qwen-3-14b",
      "lab": "Alibaba Qwen",
      "family": "Qwen 3",
      "generation": 3,
      "size_label": "14B",
      "total_params_b": 14.8,
      "active_params_b": 14.8,
      "is_moe": false,
      "release_date": "2025-04-29",
      "base_hf_id": "Qwen/Qwen3-14B-Base",
      "it_hf_id": "Qwen/Qwen3-14B",
      "bits_per_byte": 0.469764,
      "nats_per_byte": 0.325616,
      "token_ppl": 3.2014,
      "bytes_per_token": 3.5735,
      "domain_bpb": {
        "arxiv": 0.53767,
        "code": 0.389005,
        "wikipedia": 0.537895
      },
      "domain_nats_per_byte": {
        "arxiv": 0.372685,
        "code": 0.269638,
        "wikipedia": 0.372841
      },
      "eci": 136.13,
      "eci_ci_low": 133.45,
      "eci_ci_high": 138.7,
      "eci_source": "epoch_csv"
    },
    {
      "key": "qwen-3.5-35b-a3b",
      "lab": "Alibaba Qwen",
      "family": "Qwen 3.5",
      "generation": 4,
      "size_label": "35B-A3B",
      "total_params_b": 35.0,
      "active_params_b": 3.0,
      "is_moe": true,
      "release_date": "2026-02-26",
      "base_hf_id": "Qwen/Qwen3.5-35B-A3B-Base",
      "it_hf_id": "Qwen/Qwen3.5-35B-A3B",
      "bits_per_byte": 0.453614,
      "nats_per_byte": 0.314421,
      "token_ppl": 2.9391,
      "bytes_per_token": 3.4288,
      "domain_bpb": {
        "arxiv": 0.520441,
        "code": 0.374829,
        "wikipedia": 0.497256
      },
      "domain_nats_per_byte": {
        "arxiv": 0.360742,
        "code": 0.259812,
        "wikipedia": 0.344672
      },
      "eci": 143.99,
      "eci_ci_low": 141.57,
      "eci_ci_high": 146.52,
      "eci_source": "epoch_csv"
    },
    {
      "key": "qwen-3.5-9b",
      "lab": "Alibaba Qwen",
      "family": "Qwen 3.5",
      "generation": 4,
      "size_label": "9B",
      "total_params_b": 9.0,
      "active_params_b": 9.0,
      "is_moe": false,
      "release_date": "2026-02-26",
      "base_hf_id": "Qwen/Qwen3.5-9B-Base",
      "it_hf_id": "Qwen/Qwen3.5-9B",
      "bits_per_byte": 0.478418,
      "nats_per_byte": 0.331614,
      "token_ppl": 3.1175,
      "bytes_per_token": 3.4288,
      "domain_bpb": {
        "arxiv": 0.545623,
        "code": 0.398757,
        "wikipedia": 0.536864
      },
      "domain_nats_per_byte": {
        "arxiv": 0.378197,
        "code": 0.276397,
        "wikipedia": 0.372125
      },
      "eci": 139.52,
      "eci_ci_low": 137.3,
      "eci_ci_high": 141.69,
      "eci_source": "epoch_csv"
    },
    {
      "key": "gemma-4-e2b",
      "lab": "Google DeepMind",
      "family": "Gemma 4",
      "generation": 4,
      "size_label": "E2B",
      "total_params_b": 5.1,
      "active_params_b": 2.3,
      "is_moe": false,
      "release_date": "2026-04-02",
      "base_hf_id": "google/gemma-4-E2B",
      "it_hf_id": "google/gemma-4-E2B-it",
      "bits_per_byte": 0.608928,
      "nats_per_byte": 0.422076,
      "token_ppl": 4.1351,
      "bytes_per_token": 3.3632,
      "domain_bpb": {
        "arxiv": 0.705373,
        "code": 0.498065,
        "wikipedia": 0.575593
      },
      "domain_nats_per_byte": {
        "arxiv": 0.488927,
        "code": 0.345232,
        "wikipedia": 0.398971
      },
      "eci": 112.0,
      "eci_ci_low": 108.5,
      "eci_ci_high": 115.5,
      "eci_source": "fallback"
    },
    {
      "key": "gemma-4-26b-a4b",
      "lab": "Google DeepMind",
      "family": "Gemma 4",
      "generation": 4,
      "size_label": "26B-A4B",
      "total_params_b": 26.0,
      "active_params_b": 4.0,
      "is_moe": true,
      "release_date": "2026-04-02",
      "base_hf_id": "google/gemma-4-26B-A4B",
      "it_hf_id": "google/gemma-4-26B-A4B-it",
      "bits_per_byte": 0.469574,
      "nats_per_byte": 0.325484,
      "token_ppl": 2.9882,
      "bytes_per_token": 3.3632,
      "domain_bpb": {
        "arxiv": 0.544631,
        "code": 0.381736,
        "wikipedia": 0.496578
      },
      "domain_nats_per_byte": {
        "arxiv": 0.377509,
        "code": 0.264599,
        "wikipedia": 0.344202
      },
      "eci": 141.57,
      "eci_ci_low": 139.15,
      "eci_ci_high": 143.95,
      "eci_source": "epoch_csv"
    },
    {
      "key": "gemma-4-e4b",
      "lab": "Google DeepMind",
      "family": "Gemma 4",
      "generation": 4,
      "size_label": "E4B",
      "total_params_b": 8.0,
      "active_params_b": 4.5,
      "is_moe": false,
      "release_date": "2026-04-02",
      "base_hf_id": "google/gemma-4-E4B",
      "it_hf_id": "google/gemma-4-E4B-it",
      "bits_per_byte": 0.518194,
      "nats_per_byte": 0.359185,
      "token_ppl": 3.3468,
      "bytes_per_token": 3.3632,
      "domain_bpb": {
        "arxiv": 0.598185,
        "code": 0.425032,
        "wikipedia": 0.531723
      },
      "domain_nats_per_byte": {
        "arxiv": 0.41463,
        "code": 0.29461,
        "wikipedia": 0.368562
      },
      "eci": 123.0,
      "eci_ci_low": 119.5,
      "eci_ci_high": 126.5,
      "eci_source": "fallback"
    },
    {
      "key": "gemma-4-12b",
      "lab": "Google DeepMind",
      "family": "Gemma 4",
      "generation": 4,
      "size_label": "12B",
      "total_params_b": 12.2,
      "active_params_b": 11.8,
      "is_moe": false,
      "release_date": "2026-04-02",
      "base_hf_id": "google/gemma-4-12B",
      "it_hf_id": "google/gemma-4-12B-it",
      "bits_per_byte": 0.522745,
      "nats_per_byte": 0.362339,
      "token_ppl": 3.3825,
      "bytes_per_token": 3.3632,
      "domain_bpb": {
        "arxiv": 0.603575,
        "code": 0.427474,
        "wikipedia": 0.574734
      },
      "domain_nats_per_byte": {
        "arxiv": 0.418366,
        "code": 0.296302,
        "wikipedia": 0.398375
      },
      "eci": 136.0,
      "eci_ci_low": 133.0,
      "eci_ci_high": 139.0,
      "eci_source": "fallback"
    },
    {
      "key": "gemma-4-31b",
      "lab": "Google DeepMind",
      "family": "Gemma 4",
      "generation": 4,
      "size_label": "31B",
      "total_params_b": 31.0,
      "active_params_b": 30.7,
      "is_moe": false,
      "release_date": "2026-04-02",
      "base_hf_id": "google/gemma-4-31B",
      "it_hf_id": "google/gemma-4-31B-it",
      "bits_per_byte": 0.444098,
      "nats_per_byte": 0.307825,
      "token_ppl": 2.8159,
      "bytes_per_token": 3.3632,
      "domain_bpb": {
        "arxiv": 0.514496,
        "code": 0.361564,
        "wikipedia": 0.474451
      },
      "domain_nats_per_byte": {
        "arxiv": 0.356621,
        "code": 0.250617,
        "wikipedia": 0.328864
      },
      "eci": 144.09,
      "eci_ci_low": 141.72,
      "eci_ci_high": 146.55,
      "eci_source": "epoch_csv"
    }
  ]
};
