# src/dataset_configs.py

DATASET_CONFIGS = {
    "pima": {
        "path": "/mnt/i/Diabetes/data/raw/pima.csv",
        "target": "Outcome",
        "sep": ",",
        "binarise_target": False,
        "features": [
            "Pregnancies", "Glucose", "BloodPressure",
            "SkinThickness", "Insulin", "BMI",
            "DiabetesPedigreeFunction", "Age"
        ],
        "description": "PIMA Indians Diabetes Dataset",
        "population": "Female Native American, age >= 21",
        "n_features": 8
    },

    "frankfurt": {
        "path": "/mnt/i/Diabetes/data/raw/frankfurt.csv",
        "target": "Y",
        "sep": "\t",                # tab-separated
        "binarise_target": True,    # Y >= median → 1, else 0
        "features": [
            "AGE", "SEX", "BMI", "BP",
            "S1", "S2", "S3", "S4", "S5", "S6"
        ],
        "description": "Frankfurt Diabetes Dataset (UCI)",
        "population": "European cohort, mixed gender",
        "n_features": 10
    },

    "brfss": {
        "path": "/mnt/i/Diabetes/data/raw/brfss.csv",
        "target": "Diabetes_binary",
        "sep": ",",
        "binarise_target": False,
        "features": [
            "HighBP", "HighChol", "CholCheck", "BMI", "Smoker",
            "Stroke", "HeartDiseaseorAttack", "PhysActivity",
            "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare",
            "NoDocbcCost", "GenHlth", "MentHlth", "PhysHlth",
            "DiffWalk", "Sex", "Age", "Education", "Income"
        ],
        "description": "CDC BRFSS Diabetes Health Indicators",
        "population": "General US adult population",
        "n_features": 21
    }
}


def get_config(dataset_name: str) -> dict:
    if dataset_name not in DATASET_CONFIGS:
        raise ValueError(
            f"Unknown dataset: '{dataset_name}'. "
            f"Choose from: {list(DATASET_CONFIGS.keys())}"
        )
    return DATASET_CONFIGS[dataset_name]


def list_datasets() -> list:
    return list(DATASET_CONFIGS.keys())


if __name__ == "__main__":
    for name, config in DATASET_CONFIGS.items():
        print(f"\n{name.upper()}")
        print(f"  Description  : {config['description']}")
        print(f"  Population   : {config['population']}")
        print(f"  Features     : {config['n_features']}")
        print(f"  Target col   : {config['target']}")
        print(f"  Binarise     : {config['binarise_target']}")
        print(f"  Separator    : {'tab' if config['sep'] == chr(9) else 'comma'}")