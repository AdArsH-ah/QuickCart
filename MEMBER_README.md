# Member 1 – Data Generation and Ingestion

## Role Summary
Owns Stage 1 (synthetic dataset generation for 120k+ Batch 1 & 20k Batch 2 orders with intentional DQ issues), SparkSession factory, explicit StructType schemas, and Stages 2–3 distributed CSV ingestion with profiling.

## Module Input / Output Contracts
- **Input:** config/pipeline_config.yaml
- **Output:** Dict[str, DataFrame] (orders, customers, products, payments, deliveries) with StringType raw schema + _corrupt_record.

## Exact Destination Paths in Main Repository (`QuickCart-PySpark/`)
Copy each file from this ZIP into the exact matching path inside the cloned repository:
- `src/ingestion/__init__.py`
- `src/ingestion/data_generator.py`
- `src/ingestion/spark_session.py`
- `src/ingestion/schemas.py`
- `src/ingestion/ingest.py`
- `tests/test_member1_ingestion.py`

## Bundled Module-Specific Resources
- `config/pipeline_config.yaml`
- `data/sample/orders.csv`
- `data/sample/customers.csv`
- `data/sample/products.csv`
- `data/sample/payments.csv`
- `data/sample/deliveries.csv`

## Required Dependencies
- `pyspark>=3.5.0`
- `numpy>=1.24.0`
- `pyyaml>=6.0.0`
- `pytest>=7.4.0`

## Testing & Verification Instructions
```bash
source .venv/bin/activate
export JAVA_HOME=/opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home   # macOS Homebrew Java 17
PYTHONPATH=. pytest tests/test_member1_ingestion.py -v
```

## GitHub Workflow Commands (Use YOUR OWN GitHub Account!)
```bash
# 1. Clone the central team repository
git clone <YOUR_TEAM_REPO_URL>
cd QuickCart-PySpark

# 2. Create and switch to your assigned feature branch
git checkout main
git pull origin main
git checkout -b feature/member1

# 3. Extract member1.zip into a temp folder and copy assigned files into repo root
unzip /path/to/member1.zip -d /tmp/member1_pkg
cp -r /tmp/member1_pkg/src ./
cp -r /tmp/member1_pkg/tests ./
cp -r /tmp/member1_pkg/config ./
cp -r /tmp/member1_pkg/data ./

# 4. Set YOUR personal Git username and verified GitHub email
git config user.name "Your Full Name"
git config user.email "your-verified-email@example.com"

# 5. Stage, commit, and push ONLY your assigned files
git status
git add src/ingestion/__init__.py src/ingestion/data_generator.py src/ingestion/spark_session.py src/ingestion/schemas.py src/ingestion/ingest.py tests/test_member1_ingestion.py
git commit -m "feat(member1): implement data generation and ingestion modules"
git push -u origin feature/member1

# 6. Open a Pull Request on GitHub from 'feature/member1' -> 'main'
#    Ask a teammate to review, then merge!
```

> **Note:** Never spoof another member's name or email. GitHub attributes commits in the **Contributors** graph using the commit author's verified email linked to their personal GitHub account.

## Demonstration Talking Points
- Explain why explicit StructType schemas beat inferSchema=True (performance, type stability, corrupt record capture).
- Walk through intentional DQ issues & skewed Mumbai/Bengaluru city weights seeded with seed=42.
- Show PERMISSIVE mode + _corrupt_record ingestion profile output.
