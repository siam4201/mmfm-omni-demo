# MMFM-Omni: Multimodal Medical Foundation Model Demo

Interactive FastAPI + Web UI serving the **MMFM-Omni** multimodal clinical foundation model for thoracic diagnosis, evidential uncertainty quantification, and safe clinical abstention.

## Key Capabilities

- **Any-Modality Mamba SSM Trunk**: Bidirectional Selective State-Space (`10.8M` parameters) fusing 2D Chest X-Ray (CXR), 3D Volumetric CT, Longitudinal EHR (20 vitals/labs), and Clinical Notes.
- **Factorized 3D-RoPE Geometry**: Continuous millimeter coordinate embeddings (`s_z, s_y, s_x`) for volumetric CT scans.
- **Continuous Temporal Decay**: Exponential physiological signal attenuation (`t_1/2 ≈ 56 min`) for delayed vitals and lab measurements.
- **Tri-Modal GMU-V3 Gating**: Dynamic modality weighting across Visual CXR, Longitudinal EHR, and Radiologist Clinical Notes (Mode A Bi-Modal & Mode B Tri-Modal).
- **Evidential Uncertainty & Safe Abstention**:
  - **Linear Multi-Label Dirichlet Head** (`0.8032` AUROC)
  - **Deep Evidential RBF Prototype Head** (`56` clinical prototypes, `0.1398` Brier score) with centroid distance explainability and calibrated vacuity abstention (`u = K / S`).

## Run Locally

```bash
pip install -r requirements.txt
uvicorn src.app:app --host 0.0.0.0 --port 7860
```

Then open [http://127.0.0.1:7860](http://127.0.0.1:7860).

## Run with Docker

```bash
docker build -t mmfm-omni-demo .
docker run -p 7860:7860 mmfm-omni-demo
```

## Deploy for Free with GitHub Student Pack (Azure Container Apps)

1. **Push to GitHub**: Push this repo to a public GitHub repository on `main`. The workflow in `.github/workflows/build-image.yml` automatically builds and pushes `ghcr.io/<your-username>/<repo-name>:latest`.
2. **Make Package Public**: On GitHub, go to **Profile → Packages → `<repo-name>` → Package settings → Change visibility → Public** so Azure can pull the image without credentials.
3. **Activate Azure for Students**: Claim the **\$100 credit (no credit card required)** from the GitHub Student Developer Pack.
4. **Deploy in Azure Portal** (or Azure Cloud Shell):
   - **Container Apps → Create**
   - **Image source**: Docker Hub or other registries → `ghcr.io/<your-username>/<repo-name>:latest`
   - **Resources**: `1.0` vCPU, `2 Gi` Memory
   - **Scale**: Min `0` replicas, Max `1` replica (stays within Azure's monthly free grant)
   - **Ingress**: Enabled, Accepting traffic from anywhere, Target port `7860`
