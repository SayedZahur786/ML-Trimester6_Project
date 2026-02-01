# 🎓 Student Specialization Intelligence Dashboard

A machine learning-powered recommendation system that helps students discover their ideal academic specialization based on their profile and performance metrics.

## 🌟 Features

- **Personalized Recommendations**: Get tailored specialization suggestions (HFT, SWE, AI/ML)
- **Student Profile Analysis**: View complete student details and metrics
- **Cluster-Based Insights**: Understand student archetypes through clustering
- **Transparent Explanations**: See exactly which features drive each recommendation
- **Confidence Scoring**: Measure recommendation reliability
- **Strengths & Weaknesses**: Identify top skills and areas for improvement
- **Complete Similarity Breakdown**: Compare fit across all specializations

## 🚀 Live Demo

[**Try it on Streamlit Cloud**](#) _(Add your deployed URL here)_

## 📋 Prerequisites

- Python 3.8+
- pip package manager

## 🛠️ Installation

### Local Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/yourusername/RecommenderSystem.git
   cd RecommenderSystem
   ```

2. **Create virtual environment**

   ```bash
   python -m venv venv
   ```

3. **Activate virtual environment**
   - Windows:
     ```bash
     .\venv\Scripts\Activate.ps1
     ```
   - macOS/Linux:
     ```bash
     source venv/bin/activate
     ```

4. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

5. **Run the application**

   ```bash
   streamlit run app.py
   ```

6. **Open your browser** to `http://localhost:8501`

## 📦 Project Structure

```
RecommenderSystem/
│
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
│
├── student_embedding.pkl       # Student feature embeddings
├── specialization_matrix.pkl  # Specialization profiles
├── cluster_labels.pkl          # Student cluster assignments
├── feature_names.pkl           # Feature name mappings
├── student_data.pkl            # Original student data
└── scaler.pkl                  # Feature scaler (if used)
```

## 🎯 How It Works

1. **Student Embedding**: Each student is represented as a feature vector
2. **Cosine Similarity**: Measures alignment between student and specialization profiles
3. **Clustering**: Groups students with similar characteristics
4. **Feature Contribution**: Identifies which attributes drive recommendations
5. **Ranking**: Orders specializations by similarity score

## 🌐 Deployment on Streamlit Cloud

1. **Push to GitHub** (see instructions below)
2. **Go to** [share.streamlit.io](https://share.streamlit.io)
3. **Sign in** with your GitHub account
4. **Click** "New app"
5. **Select**:
   - Repository: `yourusername/RecommenderSystem`
   - Branch: `main`
   - Main file path: `app.py`
6. **Click** "Deploy!"

## 📊 Specializations

- **HFT** (High-Frequency Trading): Finance, algorithms, low-latency systems
- **SWE** (Software Engineering): Development, architecture, full-stack
- **AI/ML** (Artificial Intelligence/Machine Learning): Data science, deep learning, NLP

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

## 📧 Contact

For questions or feedback, please open an issue on GitHub.

---

**Made with ❤️ using Streamlit and scikit-learn**
