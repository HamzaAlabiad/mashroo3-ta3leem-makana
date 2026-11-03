# مشروع تعليم مكنة
### CSE382 — Team 62

A machine learning project using the **City Hotel (H2)** booking dataset for:

- **Regression:** Predicting Average Daily Rate (`ADR`).
- **Classification:** Predicting booking cancellation (`IsCanceled`).
- **Clustering:** Discovering groups of similar bookings.

## Team

| Member | Milestone 1 responsibility |
|---|---|
| Hamza Alabiad | Project setup, data verification, EDA, and preprocessing |
| Ahmed Medhat | Project setup, data verification, EDA, and preprocessing |
| Nada Morgan | Regression |
| Abdullah Youssef | Classification |
| Youssef Khaled | Clustering |

Each member documents their work for integration into the team’s progress report.

## Current Status

Initial project setup for Milestone 1. Environment setup and run instructions will be added as implementation progresses.

## Environment Setup (Windows)

Use **Python 3.14**.

Open a terminal in the repository folder containing `README.md` and `requirements.txt`, then run:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The first command creates an isolated Python environment. The second installs the exact library versions recorded in `requirements.txt`, including their supporting dependencies.

The core libraries are:

- **pandas:** loading and inspecting booking data.
- **NumPy:** numerical calculations.
- **Matplotlib:** plots and figures.
- **scikit-learn:** splitting, preprocessing, machine learning, and evaluation.

Each team member creates their own `.venv`. This folder is ignored by Git and should not be uploaded or included in the submission ZIP.
