import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.style import WD_STYLE_TYPE

def create_document():
    doc = docx.Document()

    # --- Styles ---
    # Title style
    title_style = doc.styles['Title']
    title_font = title_style.font
    title_font.name = 'Arial'
    title_font.size = Pt(24)
    title_font.color.rgb = RGBColor(0, 51, 102)
    
    # Heading 1 style
    h1_style = doc.styles['Heading 1']
    h1_font = h1_style.font
    h1_font.name = 'Arial'
    h1_font.size = Pt(16)
    h1_font.color.rgb = RGBColor(0, 51, 102)
    h1_font.bold = True

    # Heading 2 style
    h2_style = doc.styles['Heading 2']
    h2_font = h2_style.font
    h2_font.name = 'Arial'
    h2_font.size = Pt(14)
    h2_font.color.rgb = RGBColor(0, 102, 204)
    h2_font.bold = True

    # Normal style
    normal_style = doc.styles['Normal']
    normal_font = normal_style.font
    normal_font.name = 'Calibri'
    normal_font.size = Pt(11)

    # --- Title Page ---
    doc.add_heading('Explainable Artificial Intelligence (XAI) for Medical Diagnostics', level=0).alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle = doc.add_paragraph('A Predictive Model for Diabetes Risk Assessment')
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.runs[0].font.size = Pt(14)
    subtitle.runs[0].italic = True

    doc.add_paragraph('\n\n\n')
    author_info = doc.add_paragraph('Project Portfolio for Master\'s Application in Computer Science / AI\n')
    author_info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    
    doc.add_page_break()

    # --- Abstract ---
    doc.add_heading('1. Abstract', level=1)
    doc.add_paragraph(
        "Context: Diabetes is a chronic condition that requires early diagnosis and management. "
        "While Machine Learning (ML) models have shown high accuracy in predicting diabetes, their 'black box' "
        "nature limits their adoption in clinical settings where trust and interpretability are paramount.\n\n"
        "Problem: Traditional models optimize for raw accuracy, which often fails to penalize False Negatives adequately, "
        "a critical flaw in medical diagnostics. Furthermore, without physiological reasoning, clinicians cannot validate AI decisions.\n\n"
        "Methodology: This project utilizes the PIMA Indians Diabetes Dataset. To handle biological impossibilities "
        "(e.g., 0 values for Blood Pressure or BMI), a KNNImputer was deployed. The SMOTE technique was utilized to "
        "address severe class imbalance. The predictive model is powered by XGBoost, with hyperparameters rigorously tuned "
        "using Bayesian Optimization (Optuna).\n\n"
        "Novelty/Solution: The core contribution of this work is the integration of an Explainable AI (XAI) framework "
        "using SHAP (SHapley Additive exPlanations). This allows the system to output both a probability and a human-readable "
        "breakdown of the physiological drivers behind the prediction.\n\n"
        "Results: The resulting model achieves an 83%+ ROC-AUC score and a 77%+ Recall rate, ensuring high sensitivity "
        "to positive diabetic cases, and is deployed via a production-ready FastAPI application containerized with Docker."
    )

    # --- Introduction & Motivation ---
    doc.add_heading('2. Introduction & Motivation', level=1)
    doc.add_heading('The Clinical Problem', level=2)
    doc.add_paragraph(
        "Diabetes remains a major global health challenge. Early detection can drastically improve patient outcomes. "
        "However, medical professionals are hesitant to trust automated diagnostic systems that cannot explain their reasoning."
    )
    doc.add_heading('The AI Problem', level=2)
    doc.add_paragraph(
        "In healthcare, standard model accuracy is often misleading. The cost of a False Negative (failing to diagnose a diabetic patient) "
        "is significantly higher than a False Positive. Thus, optimizing for Recall (Sensitivity) is critical. Moreover, clinicians need "
        "to know why a model arrived at its conclusion to incorporate it into their clinical workflow safely."
    )
    doc.add_heading('Objectives', level=2)
    p = doc.add_paragraph()
    p.add_run("1. ").bold = True
    p.add_run("Develop a high-recall predictive model resilient to class imbalance.\n")
    p.add_run("2. ").bold = True
    p.add_run("Implement an XAI framework to interpret and rank physiological drivers for each prediction.\n")
    p.add_run("3. ").bold = True
    p.add_run("Deploy the model as a highly accessible API using modern MLOps practices.")

    # --- Data Methodology ---
    doc.add_heading('3. Data Methodology & Preprocessing', level=1)
    doc.add_paragraph(
        "The integrity of a medical AI model relies heavily on its data preprocessing pipeline. "
        "This project utilizes the PIMA Indians Diabetes Dataset, which required significant feature engineering to be clinically viable."
    )
    
    doc.add_heading('Handling Biological Impossibilities', level=2)
    doc.add_paragraph(
        "Medical datasets often contain erroneous data, such as a patient having a Body Mass Index (BMI) or Blood Pressure of 0. "
        "Rather than dropping these records or applying a naive mean imputation, this project utilized KNNImputer. This technique "
        "predicts missing physiological markers based on the features of similar patient profiles, preserving the dataset's biological validity."
    )

    doc.add_heading('Addressing Class Imbalance', level=2)
    doc.add_paragraph(
        "Medical datasets are inherently skewed towards negative cases. To prevent the model from becoming biased and overlooking "
        "diabetic patients, the Synthetic Minority Over-sampling Technique (SMOTE) was applied. This synthetically generated "
        "representative data points for the minority class."
    )

    doc.add_heading('Feature Engineering', level=2)
    doc.add_paragraph(
        "New clinical indicators were engineered to provide the model with deeper context, including the Insulin_to_Glucose_Ratio "
        "and WHO-standardized BMI_Category. These derived features capture physiological interactions that isolated variables miss."
    )

    # --- Model Architecture ---
    doc.add_heading('4. Model Architecture & Optimization', level=1)
    doc.add_paragraph(
        "XGBoost (Extreme Gradient Boosting) was selected as the core predictive engine due to its robustness in handling "
        "non-linear relationships and its native support for tree-based explainability frameworks."
    )
    
    doc.add_heading('Bayesian Optimization via Optuna', level=2)
    doc.add_paragraph(
        "Instead of relying on standard Grid Search or Random Search for hyperparameter tuning, this project utilized Optuna for "
        "Bayesian Optimization. Over 20-100 trials, the algorithm built a probabilistic model of the objective function, methodically "
        "seeking the global minimum to find the mathematically optimal parameters for the XGBoost classifier. This rigorous approach "
        "significantly boosted model stability and recall."
    )

    # --- XAI Framework ---
    doc.add_heading('5. Explainable AI (XAI) Framework', level=1)
    doc.add_paragraph(
        "The core academic and clinical novelty of this system is its Explainable AI architecture, addressing the 'Black Box' dilemma."
    )
    
    doc.add_heading('SHAP Implementation', level=2)
    doc.add_paragraph(
        "Using SHapley Additive exPlanations (SHAP), based on cooperative game theory, the model provides localized interpretability. "
        "For every single prediction made via the API, the system outputs the primary physiological drivers. For instance, rather than "
        "simply returning a 'Diabetic' label, the API explicitly states that 'Glucose' and 'BMI' were the top factors increasing the risk "
        "probability for that specific patient."
    )

    # --- Results ---
    doc.add_heading('6. Experimental Results & Evaluation', level=1)
    doc.add_paragraph(
        "The model's performance was evaluated against clinical safety standards. By optimizing the decision threshold for Sensitivity, "
        "the model achieved an 83%+ ROC-AUC score and a 77%+ Recall rate. These metrics demonstrate the model's reliability in identifying "
        "true positive diabetic cases while maintaining strong discriminative ability across varying probability thresholds."
    )

    # --- MLOps ---
    doc.add_heading('7. MLOps & Production Engineering', level=1)
    doc.add_paragraph(
        "To transition the model from an academic experiment to a practical application, it was wrapped in a FastAPI backend featuring "
        "strict Pydantic data validation schemas. The entire ecosystem is containerized using Docker, ensuring that the research is fully "
        "reproducible and immediately deployable across any cloud infrastructure."
    )

    # --- Limitations ---
    doc.add_heading('8. Limitations & Future Work', level=1)
    p = doc.add_paragraph()
    p.add_run("Limitations: ").bold = True
    p.add_run("The PIMA dataset is relatively small and restricted to one specific demographic. The model requires broader validation "
              "before it can be considered for true clinical trials.\n")
    p.add_run("Future Directions: ").bold = True
    p.add_run("The roadmap includes integrating the MIMIC-IV dataset for cross-domain validation, incorporating MLflow for rigorous "
              "experiment tracking, and developing an interactive clinical dashboard using Streamlit.")

    # --- References ---
    doc.add_heading('9. References', level=1)
    doc.add_paragraph("1. Lundberg, S. M., & Lee, Su-In. (2017). A Unified Approach to Interpreting Model Predictions. Advances in Neural Information Processing Systems, 30.", style='List Paragraph')
    doc.add_paragraph("2. Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. Journal of Artificial Intelligence Research, 16, 321-357.", style='List Paragraph')
    doc.add_paragraph("3. Chen, T., & Guestrin, C. (2016). XGBoost: A Scalable Tree Boosting System. KDD '16: Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.", style='List Paragraph')
    doc.add_paragraph("4. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. KDD '19.", style='List Paragraph')

    doc.save('Academic_Project_Report.docx')

if __name__ == '__main__':
    create_document()
    print("Document successfully created: Academic_Project_Report.docx")
