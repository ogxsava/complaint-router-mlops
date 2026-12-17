# Complaint Router: MLOps project report

Vladyslav Savchuk, December 2026

## 1. The project

Complaint Router reads a customer complaint and predicts which bank department should handle it. Clear cases are routed automatically. Uncertain cases go to an employee, whose corrections are stored.

### Where each requirement is covered

| Requirement | What was done | Section |
|---|---|---|
| Project and data | A company case, 1.6 million real complaints and the steps to prepare them | 1 |
| Data stored in Azure | Raw **and** prepared data are versioned data assets | 2: Data in Azure |
| Training in Azure | A pipeline with three steps on a cluster that switches itself off | 2: Training pipeline |
| Logging in Azure | Scores, the comparison between models, logs and tags | 2: Logging |
| Working API and its use | FastAPI with automatic documentation and a database | 3 |
| Integration in existing software | One extra call in the web form, one field for the helpdesk | 3: Integration at Scheldt Bank |
| Updating with newer data | A small change in two files starts the whole process | 3: Updating with newer data |
| Kubernetes | Two to five copies, tested under load and during failures | 4 |
| Automation with GitHub Actions | One workflow from data to a running API | 5: The automatic pipeline |
| Versioned code, data and model | Each API version can be traced back to its model, data and code | 5: Version control |
| Skipping tasks and checks | Checks decide which steps run, and a model must beat the current one | 5: Checks and skipped steps |
| Automatic update of the cluster | The new model runs in a new API version on the local cluster | 5: Updating the cluster |

### The company

Scheldt Bank is a fictional Belgian bank. Customers send complaints through a web form, and employees read each one and forward it by hand. Complaint Router sits between that form and the existing helpdesk software:

1. The web form sends the complaint text to the API.
2. The API returns a department and a confidence score, and stores the result.
3. At 60% confidence or more, the helpdesk assigns the complaint to that department.
4. Below 60%, an employee confirms or corrects the suggestion.
5. Corrections are stored, so they can be used as training data later.

### The data

The data comes from the US Consumer Financial Protection Bureau (CFPB), which published complaints with the product each customer chose. Personal details were already masked with `XXXX`.

In August 2026, the CFPB stopped including complaint texts in its regular export. The project therefore uses the bureau's official archive of earlier texts. On 15 December 2026, the archive's file server also stopped working: every file returned "404 Not Found". These are two real examples of a data source changing without warning, and the reason why the project keeps its own copy of the data in Azure.

Source: [CFPB narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/)

### Data processing

| Step | Result |
|---|---|
| Read 6 archive files | 5,474,643 complaints |
| Keep complaints with text | 1,641,694 |
| Merge old and new product names | 8 departments |
| Remove repeated texts | 512,235 removed |
| Training set, May 2018 to December 2022 | 120,000 (15,000 per department) |
| Test set, January 2023 to May 2026 | 40,000 (random sample, real proportions) |

Three choices matter most:

- **Split by date.** The model is trained on older complaints and tested on newer ones, as it would be used in practice.
- **Remove duplicates before splitting.** Many complaints are copied template letters. Without this step, the same letter could be in both sets and make the score look better than it is.
- **Balance the training set only.** Small departments get enough examples, while the test set keeps the real proportions.

The text is lowercased, the `XXXX` masks are removed and amounts are replaced by one general word. Training and the API share this code, so both treat text the same way.

### The model

The model uses TF-IDF, which turns a text into weighted words and word pairs, followed by logistic regression. It trains on a normal CPU, the model file is only 7 MB, and it gives a confidence score for each department.

### Results

| Measure | Score |
|---|---|
| Accuracy | 83.2% |
| Accuracy when always choosing the biggest department | 56.7% |
| Macro F1 (every department counts equally) | 0.765 |
| Complaints routed automatically at 60% confidence | 77.3% |
| Accuracy of those automatic decisions | 90.1% |

![Confusion matrix](images/01-confusion-matrix.png)

*Figure 1. Each row shows where one department's complaints ended up. Money transfer is often confused with bank account (19%), and debt collection with credit reporting (15%).*

### Does the model get worse over time?

| Year | Accuracy | Macro F1 |
|---|---|---|
| 2023 (January to August) | 84.1% | 0.763 |
| 2024 (August to October) | 83.7% | 0.755 |
| 2025 (September and October) | 81.3% | 0.755 |
| 2026 (May) | 78.0% | 0.764 |

Accuracy falls, but macro F1 stays about the same. Much of the fall has another cause than the model: credit reporting, one of the easier departments, drops from 59% of the test complaints in 2023 to 3% in May 2026.

Some departments did get worse. Between 2023 and 2025, the share of complaints found fell from 83% to 76% for bank account, and from 83% to 71% for personal loan. This is why the project includes retraining.

### Limitations

- The complaints are American and in English. A real Belgian bank would need Dutch and French complaints, and would retrain the model on its own data.
- Customers chose the product themselves, so some labels are wrong, and some complaints fit two departments.
- The archive gets no new texts. Later periods are used as if they were new complaints to demonstrate retraining.

## 2. Cloud AI services

The model is trained in Azure Machine Learning. The same Python code runs on a laptop and in Azure; `azure/pipeline.yml` describes the steps, the environment and the machine.

![Azure ML workspace](images/04-azure-workspace.png)

*Figure 2. The Azure ML workspace.*

### Compute

The pipeline runs on a CPU cluster with 4 cores and 14 GB of memory. The cluster starts a machine when a job arrives and goes back to 0 machines after two idle minutes, so it only costs money while it works (about $0.27 per hour).

![Compute cluster](images/05-azure-compute.png)

*Figure 3. The cluster with 0 active machines.*

### Data in Azure

Both the raw and the prepared data are stored in the workspace's blob storage and registered as data assets. A data asset has a name and a version that cannot be changed, so every model can be traced back to the exact data it was trained on.

| Data asset | Content | Created by |
|---|---|---|
| `complaints-raw` | The official archive files | The data job, only after a complete download |
| `complaints-prepared` | The cleaned training and test sets | The first step of every training pipeline |

![Data assets](images/20-azure-data.png)

*Figure 4. The raw and the prepared data in Azure ML.*

The download runs in Azure, so the files do not pass through a laptop.

### Training pipeline

| Step | What it does |
|---|---|
| Prepare | Cleans the raw data, removes duplicates, splits by date and stores the result |
| Train | Trains the model and logs its scores |
| Quality gate | Stops the pipeline when macro F1 is below 0.70 or when the new model does not beat the current one on the same complaints |

![Finished pipeline](images/06-azure-pipeline.png)

*Figure 5. The pipeline that trained version 3. The quality gate receives the new model, the prepared data and the current model.*

This run took 23 minutes. Azure can reuse the result of a step when its code and input have not changed. The package versions come from the same lock file as the rest of the project.

### Logging

| What is logged | What it is used for |
|---|---|
| Scores of the training step, with MLflow | See how good a model is, and compare runs |
| Scores of the current and the new model, and the decision | See why a model was accepted or rejected |
| Printed output and errors of each step | Find the cause of a failed job |
| Tags on jobs and models: data version, code version and macro F1 | Trace a model back to its data and code |

![Logged scores](images/07-azure-metrics.png)

*Figure 6. The scores that the training step of version 1 logged.*

![Logged comparison](images/21-azure-gate-metrics.png)

*Figure 7. The quality gate of version 3 logged both scores and its decision.*

The logs have already solved a real problem. When the download of newer data failed, the Azure log showed the "404 Not Found" error of the archive's file server. The same check showed that Azure had registered the empty result as a data version. Since then, data is only registered after a complete download.

### Model registration

A model is registered only if every step succeeds, so a model that is not good enough never gets a version number.

![Registered models](images/19-model-versions.png)

*Figure 8. Three registered versions. Version 2 was registered because it beat version 1, and version 3 because it beat version 2.*

The scores of version 1 in Azure are the same as on the laptop: 83.2% accuracy and a macro F1 of 0.765. Very small differences between two trainings are possible, as section 5 shows.

## 3. FastAPI and integration

The API loads the trained model once at start-up. FastAPI checks every request and creates the documentation page automatically.

| Endpoint | Purpose |
|---|---|
| `POST /predict` | Predict the department, store the result and decide whether it needs review |
| `POST /feedback` | Confirm or correct a department |
| `GET /complaints` | List complaints, optionally only those waiting for review |
| `GET /stats` | Counts for the employee screen |
| `GET /health` and `GET /ready` | Tell Kubernetes whether the API is alive and ready. `/ready` also shows the API and model version |

![FastAPI documentation](images/09-api-docs.png)

*Figure 9. The documentation page that FastAPI creates.*

![Prediction](images/10-api-predict.png)

*Figure 10. A clear complaint: 99% confidence, so it is routed automatically.*

### Integration at Scheldt Bank

The existing web form only needs one extra call:

```
POST /predict
{"text": "A collector keeps calling me about a debt that is not mine."}
```

The helpdesk software reads `final_department` from the answer. If it has a value, the complaint is assigned to that department. If it is empty, the complaint appears on the employee screen. Any software that can send a web request can use the API, so the bank does not have to replace its helpdesk.

### Updating with newer data

New complaints arrive every day, and section 1 shows that the model slowly gets worse on newer ones. Updating it takes a small change in two files:

1. Add the new files as a new data version in `download.py`. Existing versions never change.
2. Enter the number of that version in `azure/pipeline.yml`, and the date from which complaints are used for testing.
3. Open a pull request. The tests run, and a colleague can check the change.
4. Merge it. The workflow in section 5 does the rest: it stores the data in Azure, trains a model, compares it with the current one, builds a new API version and updates the cluster.

If the new model is not better, the current one stays in use. Nothing changes for the web form and the helpdesk: the address and the answers of the API stay the same, and Kubernetes replaces the copies one by one without downtime.

This process was used for version 3, which also learned from 21,316 complaints from September and October 2025. Those complaints were already in Azure as part of data version 1, so only the date had to change.

The corrections that employees make are stored with the complaint text, but are not used for training yet. In a real bank, exporting them as a new data version would be the next step.

### Database

Every complaint is stored with its prediction, confidence, model version and final department. This makes it possible to see which model version made a decision, and to use corrections as new training data. The API uses PostgreSQL in Docker and Kubernetes, and a simple SQLite file during development.

### Employee screen

![Employee screen](images/11-employee-screen.png)

*Figure 11. The model hesitates (45%), so an employee changes "Money transfer" to "Bank account".*

### Limitation

The API has no login yet. At a real bank it would only be reachable inside the company network, with authentication, and the stored complaints would fall under GDPR.

## 4. Docker and Kubernetes

### Docker

The Docker image contains the API and one trained model, so every image version belongs to exactly one model version. It is built in two stages to leave build tools out, and the API does not run as administrator.

Docker Compose starts the API together with PostgreSQL. The API waits until the database is ready. The complaints are stored in a volume: in a test, a prediction and its correction were still there after the API restarted.

![Docker Compose](images/13-docker.png)

*Figure 12. The API and the database running in Docker.*

![Stored complaints](images/12-database.png)

*Figure 13. Two stored complaints. The second one was corrected by an employee.*

### Kubernetes

The application runs on a local Kubernetes cluster in Docker Desktop. A cloud cluster costs money for as long as it is on, and the same files can be used there later.

![Running pods](images/14-kubernetes-pods.png)

*Figure 14. Two copies of the API and one database with its own storage.*

| Part | Why |
|---|---|
| Deployment with 2 to 5 API copies | The API keeps working when one copy stops |
| StatefulSet with a volume for PostgreSQL | Complaints survive a restart of the database |
| Startup, liveness and readiness checks | A copy that hangs is restarted, and a copy without a database gets no requests |
| Autoscaler | Adds copies when they use more than 60% of their reserved CPU |
| Rolling update | A new version starts before the old one stops |
| Secret | The database password is not stored in Git |
| Security settings | No administrator rights and a read-only file system |

### What was tested

| Test | Result |
|---|---|
| Delete the database pod | It came back with the stored complaint. Meanwhile, the API reported that it was not ready (503) |
| Delete an API pod | Kubernetes replaced it within seconds |
| Restart the whole cluster | The application and its data came back by themselves in about a minute |
| 150 seconds of heavy load | 2 copies became 5; 66,130 requests, 0 failed |
| After the load | Back to 2 copies in about 105 seconds |
| Update and roll back during constant requests | 23,140 requests, 0 failed |

![Autoscaling](images/15-kubernetes-scaling.png)

*Figure 15. A second, shorter load test: the autoscaler goes from 2 to 5 copies and no request fails.*

![Rolling update](images/16-kubernetes-update.png)

*Figure 16. An update from image 1 to 1.1 while requests keep coming in. Image 1.1 contains the same model with another version number, to test the update itself.*

The load stayed far above the 60% target, even with 5 copies. With this much traffic in production, the maximum would have to be higher. All copies also run on one computer here, so this setup does not protect against a failure of that computer.

## 5. Automation and version control

Every change is made on its own branch and reaches `main` through a pull request. GitHub Actions runs the tests on each pull request on a clean Linux machine, with the exact package versions from `uv.lock`.

![Pull request with passed tests](images/02-pull-request.png)

*Figure 17. The first pull request. The tests passed and there are no conflicts, so it can be merged.*

![Steps of the test run](images/03-actions-run.png)

*Figure 18. The same test run in GitHub Actions. Installing the packages and running the tests takes 22 seconds in total.*

### The automatic pipeline

One GitHub Actions workflow goes from data to a running API. It starts after every change on `main`, or with a button.

| Step | What it does | Runs on |
|---|---|---|
| 1. Check | Decides which of the next steps are needed | Laptop |
| 2. Data | Downloads a new data version in Azure and registers it | Laptop, work in Azure |
| 3. Train | Runs the Azure ML pipeline and releases the model if it is better | Laptop, work in Azure |
| 4. Build and test | Builds the API, tests it on a temporary Kubernetes cluster and publishes the image | GitHub |
| 5. Deploy | Updates the local Kubernetes cluster and tests it | Laptop |

The school account cannot give GitHub its own access to Azure, and GitHub cannot reach a cluster on a laptop. Steps 1, 2, 3 and 5 therefore run on a self-hosted runner: a small program on the laptop that fetches jobs from GitHub and is already signed in to Azure. Pull requests never use it. They only run the tests and step 4 on GitHub's own machines, without publishing anything.

![Complete workflow run](images/17-workflow-run.png)

*Figure 19. The run that trained and deployed version 3. Only the download was skipped, because this data was already in Azure. After the merge, the run took 33 minutes without any manual step.*

### Checks and skipped steps

| Check | Result |
|---|---|
| Is this data version already in Azure? | If so, the download is skipped |
| Did the data, the training code or the settings change since a finished training? | If not, training is skipped |
| Did the API, its packages or the Kubernetes files change since the last API version? | If not, and there is no new model, building and deploying are skipped |
| Does the new model beat the current one on the same complaints? | If not, it is not registered and not deployed |
| Does the API work on a temporary cluster? | If not, it is not published |
| Does the API work on the local cluster? | If not, Kubernetes goes back to the previous version |

For the second check, the workflow calculates a short code from all files that determine the model and stores it as a tag on the Azure job. A change in the API alone does not change this code, so it never starts an expensive training.

Four real runs on 15 December 2026 show the difference:

| Run | Data | Train | Build and test | Deploy | Time |
|---|---|---|---|---|---|
| 1. New data version, but the archive was offline | **Failed** | Skipped | Skipped | Skipped | 8 min |
| 2. Newer complaints from the stored data | Skipped | Done | Done | Done | 33 min |
| 3. Started again without a change | Skipped | Skipped | Skipped | Skipped | 33 s |
| 4. Fixes in the download and deployment code | Skipped | **Model rejected** | Done | Done | 31 min |

In the first run, the failed download stopped everything after it, and the cluster kept working with its old version. The new data version itself still has to be downloaded when the archive is back.

![Skipped steps](images/18-workflow-skipped.png)

*Figure 20. The third run. The check found no changes, so all other steps were skipped. It took 33 seconds.*

The fourth run shows that the quality gate can also say no. One of the fixes was in the `azure` folder, so the check asked for a new training. The data and settings were the same, so the new model was almost equal to version 3: a macro F1 of 0.7856 against 0.7862. It was not better, so it was rejected. The fixed code was still released, as API 1.3.1 with model version 3.

This run also taught two things:

- **The check is a little too careful.** The changed file only describes the download and cannot change the model.
- **Two trainings on the same data are not exactly equal.** The model keeps the 100,000 most common words and word pairs. At that limit, some occur equally often (62 times) and do not all fit. The two runs chose differently for 25 of them. Because a score can differ a little by chance, a minimum improvement would be a good addition to the quality gate.

### Version control

| What | Version | Where it is stored |
|---|---|---|
| Code | Commit | GitHub |
| Data | `complaints-raw:1` | Azure ML data assets |
| Model | `complaint-router:3` | Azure ML model registry and the GitHub release `model-v3` |
| API | `1.3.0` | Git tag `v1.3.0` and the image in the private GitHub registry |

The API version has three numbers. The first one changes by hand, when existing software would stop working with the API. The second one is the model version. The third one goes up when only the code changed. API 1.3.0 therefore contains model version 3, and API 1.3.1 contains the same model with newer code. The model has tags in Azure with its data version and commit.

![Releases](images/22-releases.png)

*Figure 21. The releases of the models and the API on GitHub.*

### Updating the cluster

The last step gets the tested image, loads it into the local cluster and starts a rolling update. It then sends a complaint, corrects its department and reads it back from the database. The database and its password stay the same.

![Updated cluster](images/23-cluster-updated.png)

*Figure 22. The local cluster after the automatic update from model version 1 to API 1.3.0 with model version 3.*

The automatic return to the previous version has not been needed in a real run yet. Going back was tested by hand in section 4.

### Retraining results

The archive has no new complaints, so later periods play that role:

| Model | Trained on complaints up to | Tested on |
|---|---|---|
| Version 1 | December 2022 | January 2023 to May 2026 |
| Version 2 | October 2024 | September to October 2025 and May 2026 |
| Version 3 | October 2025 | May 2026 |

The settings were chosen before training version 2, on complaints that are not part of its final test:

| Period | Used for |
|---|---|
| May 2018 to August 2023 | Training six versions with different settings |
| August to October 2024 | Choosing the best settings |
| September to October 2025 and May 2026 | Final comparison with version 1 |

| Maximum per department | `alpha` | Vocabulary | Macro F1 | Accuracy |
|---|---|---|---|---|
| 15,000 | 0.3 | 100,000 | 0.740 | 82.0% |
| 15,000 | 1.0 | 100,000 | 0.748 | 83.2% |
| 15,000 | 3.0 | 100,000 | 0.747 | 83.3% |
| **40,000** | **1.0** | **100,000** | **0.761** | **84.0%** |
| 40,000 | 3.0 | 100,000 | 0.758 | 84.0% |
| 40,000 | 1.0 | 250,000 | 0.763 | 84.3% |

More examples helped most. The larger vocabulary scored 0.002 higher but made the model 2.5 times as big, so the smaller model was chosen.

Version 2 and version 1 were then compared on the same complaints:

| Measure, on the same 40,000 complaints | Version 1 | Version 2 |
|---|---|---|
| Accuracy | 80.7% | **81.3%** |
| Macro F1 | 0.772 | **0.780** |
| Complaints routed automatically | 75.8% | **79.5%** |
| Accuracy of those automatic decisions | 87.8% | 87.8% |

Version 2 has a better F1 score for all eight departments. The improvement is small, but larger than chance: in 2,000 random resamples of the test set, the macro F1 gain was between 0.006 and 0.011 in 95% of cases. The practical gain is that 3.8 percentage points more complaints are routed automatically, with the same accuracy.

Version 3 uses the same settings with newer complaints. All three versions were scored on all 15,480 complaints from May 2026, which none of them was trained on. Section 1 used a random sample of this month, so its scores for version 1 differ slightly.

| Measure | Version 1 | Version 2 | Version 3 |
|---|---|---|---|
| Accuracy | 78.2% | 79.7% | **81.0%** |
| Macro F1 | 0.757 | 0.773 | **0.786** |
| Complaints routed automatically | 70.6% | 76.7% | **77.4%** |
| Accuracy of those automatic decisions | 87.0% | 87.4% | **88.7%** |

Each version trained on newer complaints scores better on the newest ones. From version 2 to 3, the macro F1 gain was between 0.010 and 0.017 in 95% of 2,000 random resamples. Credit reporting improved most, but with an F1 score of 0.47 it is still the weakest department in this period, where it has only 372 complaints.
