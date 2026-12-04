# 🧬 MTGP-DFSRC: Multitask Genetic Programming for Dynamic Feature Selection & Rule Construction

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![Framework: DEAP](https://img.shields.io/badge/framework-DEAP-orange.svg)](https://github.com/DEAP/deap)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/azkhan980/MTGP-DFSRC-Multitask-Genetic-Programming)

> **Official Repository for MTGP-DFSRC** — An evolutionary multitask framework designed for dynamic feature selection, Explainable AI (XAI) symbolic rule extraction, and class imbalance optimization across streaming data environments.

---

## 📌 Executive Summary & Key Features

Modern dynamic stream engines face two primary challenges: **extreme class imbalance** and **concept drift**. Standard ensemble models (e.g., XGBoost, Random Forest) act as opaque black boxes under shifting data windows. **MTGP-DFSRC** solves this by leveraging Evolutionary Multitask Learning (EMTL) to simultaneously evolve sparse binary feature masks and human-interpretable symbolic trees across multiple related tasks.

### 🌟 Key Innovations
* 🧬 **Dual-Chromosomal Encoding:** Every individual pairs a binary feature mask ($m \in \{0, 1\}^D$) with a variable-depth syntax tree ($S_i$).
* 🔄 **Multifactorial Knowledge Transfer:** Cross-task sub-tree building block exchange via assortative mating ($rmp=0.30$) accelerates evolutionary convergence.
* 🎯 **Multi-Objective Pareto Fitness:** Balances $F_\beta$ recall optimization, feature parsimony penalization, and structural tree-depth control to prevent code bloat.
* 🔍 **Intrinsic XAI Auditing:** Generates mathematical rule expressions directly without relying on post-hoc local approximations (such as SHAP or LIME).

---

## 🚀 Quick Start Guide

### ☁️ Option 1: Run in Google Colab (One-Click Setup)

Click the **Open in Colab** badge above or navigate to [Google Colab](https://colab.research.google.com) and create a **+ New notebook**.

#### **Cell 1: Environment Setup & Repository Clone**
```bash
!pip install -q deap numpy scikit-learn pandas matplotlib
!git clone https://github.com/azkhan980/MTGP-DFSRC-Multitask-Genetic-Programming.git
%cd MTGP-DFSRC-Multitask-Genetic-Programming
```

#### **Cell 2: Execute Evolutionary Search**
```bash
!python main.py
```

---

### 💻 Option 2: Run Locally (Terminal / Command Prompt)

```bash
# Step 1: Clone the Repository
git clone https://github.com/azkhan980/MTGP-DFSRC-Multitask-Genetic-Programming.git
cd MTGP-DFSRC-Multitask-Genetic-Programming

# Step 2: Install Required Dependencies
pip install -r requirements.txt

# Step 3: Run Main Evolutionary Experiment
python main.py
```

---

## 📁 Repository Architecture

```text
MTGP-DFSRC-Multitask-Genetic-Programming/
├── main.py                  # Main evolutionary loop & experiment execution engine
├── dual_chromosome.py       # Dual-chromosomal initialization & primitive sets
├── operators.py             # Multifactorial crossover (rmp) & dual-mutation logic
├── fitness.py               # F-beta recall, feature sparsity & parsimony evaluator
├── data_generator.py        # Dynamic stream dataset generation & benchmark tasks
├── requirements.txt         # Project dependencies (DEAP, NumPy, Scikit-Learn)
└── README.md                # Project documentation & execution guide
```

---

## 👨‍💻 Author Profile & Contact

| Author Details | Information |
| :--- | :--- |
| **Name** | **Azeem Ahmed Khan** |
| **Academic Background** | MSc Data Science |
| **Institution** | University of East London (UEL) |
| **Department / Center** | Department of Computer Science / Center for Data Science & AI (CDSAI) |
| **Research Interests** | Genetic Programming, Evolutionary Multitask Learning, Feature Selection, Explainable AI (XAI), Class Imbalance |
| **GitHub Repository** | [azkhan980/MTGP-DFSRC](https://github.com/azkhan980/MTGP-DFSRC-Multitask-Genetic-Programming) |
| **Email Contact** | [azkhan980@gmail.com](mailto:azkhan980@gmail.com) |

---

## 📜 License
This project is open-sourced under the [MIT License](LICENSE).