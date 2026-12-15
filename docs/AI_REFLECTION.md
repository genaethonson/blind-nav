# AI Assistance Reflection


## 1. Which AI tool or model did you use?
Claude (Anthropic), through the Claude app (chat with file tools and a code workspace). 

## 2. All prompts or queries you used
The full conversation is attached as an appendix (exported chat). The main prompts, in order:

**Idea and hardware**
1. " Specs for my iPhone 15 Pro Max LiDAR "


**Debugging**
2.  Pasted screenshots and errors: Python 3.14 packages, `Connect failed, Error code=3` (Record3D),
    `usbmuxd_get_device_list: error opening socket`, text-to-speech only speaking once, `ModuleNotFoundError: blindnav`,
    `Expand-Archive` with a duplicate `data.yaml`, the cloud policy error when restarting the instance, OpenCV with no
    window support, and the slow load test.

**Results and documentation**
3.  "Format these results better"

## 3. At what stages did you use AI assistance?
| Stage | Used AI? | What for |
|---|---|---|
| Project design and architecture | Yes | Choosing iPhone + LiDAR streamed over USB to the laptop
| Coding (live pipeline, API, app) | Yes | The `blindnav` package, `live_pipeline.py`, the FastAPI service, the Streamlit app, Dockerfile, CI workflow, scripts
| Debugging (USB connection, speech, Python version, paths) | Yes | Interpreting error messages and screenshots |
| Testing | Yes | The automated tests; I ran them and the load test myself |
| Documentation | Yes | Drafts of the README, scope, data, cloud and results documents, which I reviewed and edited |
| Training and evaluation | Partly | The training script and commands, and reading the results; the AWS account, GPU quota requests, instance and run were done by us |

## 4. How did AI impact your work?
- **What was helpful:** It turned a vague idea into a working design quickly
- **What was limiting or wrong:**
  - Code and commands were written without being run on my laptop or phone, so many problems only showed up when I ran
    them
  - The assistant could not see my screen, AWS console or iPhone, so I had to report what I saw.

## 5. What is your own work versus AI-generated?
- **My own work:** filming the 25 videos; labeling and correcting boxes in Roboflow and building the dataset
  versions; creating the AWS account and requesting GPU quota; launching, connecting to and running training on the
  cloud instance; running and fixing every command on my laptop; testing with the iPhone; measuring distance
  accuracy against a tape measure; deciding what to report.
- **Started from AI output (then run, changed or corrected by me):** the source code, scripts, tests, Docker and CI
  files, and first drafts of the documents.
