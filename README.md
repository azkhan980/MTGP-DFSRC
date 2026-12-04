===================================================================
MTGP-DFSRC: MULTITASK GENETIC PROGRAMMING FOR DYNAMIC FEATURE 
SELECTION & RULE CONSTRUCTION IN IMBALANCED ENVIRONMENTS
===================================================================

Official repository for MTGP-DFSRC.

-------------------------------------------------------------------
FEATURES
-------------------------------------------------------------------
- Dual-Chromosomal Encoding: Binary feature selection mask + syntax tree.
- Multifactorial Knowledge Transfer: Assortative mating and cross-task 
  building block exchange.
- Multi-Objective Evaluation: Pareto fitness combining F-beta recall 
  optimization, feature parsimony, and tree-depth penalties.


-------------------------------------------------------------------
QUICK START: GOOGLE COLAB EXECUTION
-------------------------------------------------------------------
Open https://colab.research.google.com and click "+ New notebook".

Cell 1 (Setup Environment & Clone Repository):

<code>!pip install -q deap numpy scikit-learn pandas matplotlib</code><br>
<code>!git clone https://github.com/azkhan980/MTGP-DFSRC-Multitask-Genetic-Programming.git</code><br>
<code>%cd MTGP-DFSRC-Multitask-Genetic-Programming</code>

Cell 2 (Run Evolutionary Search Experiment):

<code>!python main.py</code>


-------------------------------------------------------------------
QUICK START: LOCAL TERMINAL / COMMAND PROMPT EXECUTION
-------------------------------------------------------------------
Step 1: Clone Repository
git clone https://github.com/azkhan980/MTGP-DFSRC-Multitask-Genetic-Programming.git
cd MTGP-DFSRC-Multitask-Genetic-Programming

Step 2: Install Dependencies
pip install -r requirements.txt

Step 3: Run Script
python main.py


-------------------------------------------------------------------
AUTHOR INFORMATION
-------------------------------------------------------------------
Azeem Ahmed Khan  
Department of Computer Science / CDSAI  
MSc Data Science, University of East London  
Email: azkhan980@gmail.com
===================================================================
