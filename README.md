# TiffinRocket – Customer Complaints Analyser

**AZ4C Campus Challenge · Level 2**

TiffinRocket is a customer complaints analysis system designed to help food-delivery companies understand customer feedback. It automatically classifies reviews based on their theme and sentiment and generates a weekly report highlighting the top three customer complaints.

The project also includes an Ocean Blue web dashboard that allows operations managers to explore customer feedback, monitor complaint trends and generate reports without writing code.

## Quick Start

### Requirements

- Python 3.10 or newer
- Git
- No AI API key or internet connection required to run the application

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>

# 2. Create a virtual environment
python -m venv .venv

# Windows PowerShell
.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate your dataset
python data/generate.py --me your.email@example.com

# 5. Run the tests
python -m pytest

# 6. Generate weekly reports
python run_weekly_report.py

# 7. Start the dashboard
python app.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

Use the email address associated with your AZ4C invitation when generating the dataset.

## What the Project Does

The main implementation is inside the `reviews/` package. The two important functions are:

| Function                             | Description                                                                                                             |
| ------------------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| `classify(texts)`                    | Classifies each review into a theme and sentiment while preserving the input order.                                     |
| `weekly_report(reviews, week_start)` | Generates a weekly report containing the top three negative complaint themes, their counts and representative examples. |

### 1. Review Classification

Each customer review is assigned one of the following themes:

- `late_delivery`
- `cold_food`
- `wrong_item`
- `rude_staff`
- `price`
- `app_issue`
- `other`

Each review is also assigned a sentiment:

- `positive`
- `negative`
- `neutral`

Example:

```python
classify(["great, only 90 minutes late 👏"])
```

Expected classification:

```python
[
    {
        "theme": "late_delivery",
        "sentiment": "negative"
    }
]
```

The classifier also considers sarcastic expressions and variations in customer language.

### 2. Weekly Complaint Report

The `weekly_report()` function identifies the three most frequently reported negative complaint themes within a seven-day period.

Each entry contains:

- Complaint theme
- Number of reviews
- One representative customer review

When counts are equal, themes are sorted alphabetically. The earliest review is selected as the example.

### 3. Web Dashboard

The application uses Flask for the backend and HTML, CSS and JavaScript for the frontend.

The dashboard includes:

- **KPI Cards:** Total reviews, negative reviews, positive reviews and negative review percentage.
- **Top 3 Problems:** Displays the most common complaints, their share and a real customer example.
- **Review Trends:** Shows weekly changes in negative reviews.
- **Sentiment Analysis:** Displays the positive, negative and neutral review distribution.
- **Theme Analysis:** Shows the distribution of complaints across different categories.
- **Live Classifier:** Allows users to enter reviews and check their predicted theme and sentiment.
- **Review Browser:** Provides searchable and filterable customer reviews.
- **CSV Export:** Downloads the weekly complaint report in CSV format.
- **Week Selection:** Allows managers to view reports for different weeks.
- **Responsive Design:** Supports smaller screens and mobile devices.

## API Endpoints

| Endpoint                                      | Description                               |
| --------------------------------------------- | ----------------------------------------- |
| `GET /api/weeks`                              | Returns available week start dates.       |
| `GET /api/report?week=YYYY-MM-DD`             | Returns the weekly complaint report.      |
| `GET /api/trend`                              | Returns weekly review statistics.         |
| `GET /api/reviews?week=&theme=&sentiment=&q=` | Returns filtered customer reviews.        |
| `POST /api/classify`                          | Classifies customer-provided review text. |
| `GET /api/export?week=YYYY-MM-DD`             | Downloads the weekly report as CSV.       |

## Project Structure

```text
TiffinRocket/
│
├── reviews/
│   ├── __init__.py
│   ├── classifier.py
│   └── llm.py
│
├── data/
│   └── generate.py
│
├── research/
│   ├── compare.py
│   ├── tune.py
│   └── RESEARCH.md
│
├── tests/
│   └── test files
│
├── static/
│   ├── index.html
│   ├── style.css
│   └── app.js
│
├── app.py
├── run_weekly_report.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How It Works

### Classification Approach

The classifier uses two Linear Support Vector Machine (SVM) models:

1. One model predicts the complaint theme.
2. Another model predicts the sentiment.

Both models are trained using the 600 labelled reviews provided in the dataset.

The text is converted into numerical features using TF-IDF with word pairs and character n-grams (2–5 characters).

Character n-grams help the classifier handle spelling variations and informal expressions such as "cuold" and "thanda".

The models are trained when `classify()` is first called and reused for subsequent predictions.

### Weekly Report Generation

The weekly reporting process:

1. Selects reviews within the specified seven-day period.
2. Uses existing labels and classifies reviews with missing labels.
3. Considers negative reviews belonging to valid complaint categories.
4. Counts the reviews for each complaint theme.
5. Sorts themes by complaint count, using alphabetical order to resolve ties.
6. Returns the top three themes with their counts and earliest review examples.

### Model Evaluation

Different classification approaches were considered, including:

- Keyword-based rules
- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Machine

The approaches were compared before selecting Linear SVM for the final implementation.

The reported cross-validation results are approximately:

- Theme accuracy: 0.91
- Sentiment accuracy: 0.88

Further details about the experiments, comparisons and observations are documented in `research/RESEARCH.md`.

## Challenges and Learnings

During development, I worked on several challenges:

**1. Reviews containing multiple complaints**

Some customers mention more than one problem in a single review. Handling these reviews correctly was challenging because the classifier needs to identify the most relevant complaint.

**2. Sarcastic customer feedback**

Reviews such as "great update, now nothing loads" can be difficult to classify because positive words may appear in a negative context.

**3. Spelling variations and Hinglish**

Customers do not always write reviews using standard English. Character n-grams help handle informal spellings and variations in customer language.

**4. Dataset label inconsistencies**

Some labelled reviews appeared to have incorrect labels. These observations helped me understand the importance of data quality and its impact on model evaluation.

## Future Improvements

Some improvements that could be added in future versions include:

- Using an AI model for reviews where the classifier has low confidence.
- Improving classification of sarcastic reviews and reviews containing multiple complaints.
- Adding CSV upload functionality for new customer reviews.
- Improving classification accuracy for different regional languages and Hinglish expressions.

## AI Tools and My Contribution

I used **Claude (Anthropic) as an AI coding assistant** during the development of this project. It helped me understand implementation approaches, generate initial code suggestions, troubleshoot issues and improve different parts of the application.

My contribution was not limited to generating code through AI. I was involved in understanding the problem requirements, deciding the features needed for the application and working on the overall implementation.

Some of my contributions include:

- Understanding the customer complaint analysis problem and defining the required functionality.
- Exploring and comparing different text-classification approaches before selecting Linear SVM.
- Working on the research and experiments to understand the performance of different approaches.
- Deciding the dashboard layout and Ocean Blue visual design.
- Reviewing the generated code, running the application and checking its functionality.
- Testing different types of customer reviews, including sarcastic expressions and Hinglish examples.
- Identifying areas where the classification approach could be improved.

This project helped me gain practical experience with Python, text classification, machine learning concepts, Flask, API development, testing and building a user-friendly dashboard.

## Notes for Evaluation

- The `reviews/` package contains the main functions evaluated by the hidden tests.
- Keep the original package structure and function names unchanged.
- Generate your own dataset using the email associated with your invitation.
- The generated `data/reviews.csv` file is not committed to GitHub.
- No API keys or private credentials should be included in the repository.
- The optional LLM client reads configuration from environment variables.

