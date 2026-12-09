
//prac trial for thinking aloud 
//initial calibration
//validation trials
//decision trials
// Randomize and select 20
var scam_all = utils.shuffle(scam_all);
var train_scam = utils.shuffle(train_scam);
var ham_all = utils.shuffle(ham_all);
//#var selected_messages = jsPsych.randomization.shuffle(messages).slice(0,20);


var jsPsych = initJsPsych({
    on_close: ()=>upload_data(),
    on_finish:()=>upload_data(),
  });

function getRandomInt(min, max) {
    return Math.floor(Math.random() * (max - min + 1)) + min;
  }
  
function shuffleFeatureOrder(item) {
  const entries = Object.entries(item.features);

  // Fisher-Yates shuffle
  for (let i = entries.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [entries[i], entries[j]] = [entries[j], entries[i]];
  }

  return entries;  // returns: [ [featName, value], ... ]
}


train_scam = train_scam.map(item => ({
  ...item,
  shuffled_features: shuffleFeatureOrder(item)
}));


function sampleScamsBalanced(data, sampleSize = 30) {
  const scams = data.filter(d => d.scam === 1);

  const features = [
    "Authority and Impersonation",
    "Urgency and Scarcity",
    "Fear and Intimidation",
    "Pretext and Trust",
    "Phantom Riches"
  ];

  // Track feature counts
  const featureCounts = Object.fromEntries(features.map(f => [f, 0]));

  // Shuffle helper
  const shuffle = arr =>
    arr
      .map(x => ({ x, r: Math.random() }))
      .sort((a, b) => a.r - b.r)
      .map(o => o.x);

  let shuffled = shuffle(scams);
  const selected = [];

  while (selected.length < sampleSize && shuffled.length > 0) {

    let bestItem = null;
    let bestScore = -Infinity;

    // Compute best item
    for (const item of shuffled) {
      let score = 0;

      for (const feat of features) {
        if (item.features[feat] === 1) {
          const diff =
            Math.max(...Object.values(featureCounts)) - featureCounts[feat];
          score += diff + 1;
        }
      }

      if (score > bestScore) {
        bestScore = score;
        bestItem = item;
      }
    }

    // ⭐ SAFETY FIX: If bestScore stayed -Infinity, fallback to RANDOM
    if (bestScore === -Infinity || bestItem === null) {
      console.log("Balanced picker stuck — selecting random scam instead.");
      bestItem = shuffled[Math.floor(Math.random() * shuffled.length)];
    }

    // Add the chosen item
    selected.push(bestItem);

    // Update features
    for (const feat of features) {
      if (bestItem.features[feat] === 1) {
        featureCounts[feat]++;
      }
    }

    // Remove bestItem from pool
    shuffled = shuffled.filter(x => x !== bestItem);
  }

  console.log("Final feature counts:", featureCounts);
  return selected;
}

function randomSample(arr, n) {
  return arr
    .map(x => ({ x, r: Math.random() }))
    .sort((a, b) => a.r - b.r)
    .slice(0, n)
    .map(o => o.x);
}

var subject_id  =  this.jsPsych.randomization.randomID(7);
var nBaseline = 4;
var nTrain = 5;
var nTest = 4;
var num_correct=0;
var bonus = 10;
var default_pay = 2;


const training_scam = sampleScamsBalanced(train_scam, nTrain);
const used_samples_1 = new Set(training_scam.map(item => item.id));

const hamPool = ham_all.filter(
  d => !used_samples_1.has(d.id)
);
//sample 5 hams 
const training_ham = randomSample(hamPool, nTrain);
const trainingSet = [...training_ham, ...training_scam];
const shuffledTrainingSet = randomSample(trainingSet, trainingSet.length);


const used_samples_2 = new Set(training_ham.map(item => item.id));

const scamPool = scam_all.filter(
  d => !used_samples_1.has(d.id)
);

const test_scam = sampleScamsBalanced(scamPool, nBaseline + nTest);


const used_samples_3 = new Set(test_scam.map(item => item.id));

const hamPool2 = ham_all.filter(
  d => !used_samples_1.has(d.id) && !used_samples_2.has(d.id) && !used_samples_3.has(d.id)
);

const test_ham = randomSample(hamPool2, nBaseline + nTest);

const valiationSet = [...test_scam, ...test_ham];
const shuffledTestSet = randomSample(valiationSet, valiationSet.length);


const scams = shuffledTestSet.filter(d => d.scam === 1);
const hams  = shuffledTestSet.filter(d => d.scam === 0);
const halfScam = Math.floor(scams.length / 2);
const halfHam  = Math.floor(hams.length / 2);

const scam_A = scams.slice(0, halfScam);
const scam_B = scams.slice(halfScam);

const ham_A = hams.slice(0, halfHam);
const ham_B = hams.slice(halfHam);

const valSetA = [...scam_A, ...ham_A];
const valSetB = [...scam_B, ...ham_B];

const valSetA_shuffled = randomSample(valSetA, valSetA.length);
const valSetB_shuffled = randomSample(valSetB, valSetB.length);





var start_exp_survey_trial = {
  type: jsPsychSurveyText,
  questions: [
    {prompt: "What's your Prolific ID? ", rows: 2, columns:50 , required:true}, 
  ],
  preamble: `<div>Please enter the following questions to begin today's study.</div>`,
};


var fullscreenEnter = {
  type: jsPsychFullscreen,
  message: `<div style="text-align: left; margin-left: 250px; margin-right: 250px">

  <p> <b>Important</b>: Your computer will  enter full-screen mode for this task. Please do NOT exit full-screen mode or close the browser window until you have completed the entire task.</br></br>
 When you are ready to begin, press the Continue.</p></div>`,
  fullscreen_mode: true,
  on_finish: function () {
   // document.body.style.cursor = 'none'
  }
};


// Randomize mapping ONCE per participant
const subjectChoiceMapping = jsPsych.randomization.shuffle([
  { key: 0, label: "Report Scam" },
  { key: 1, label: "Looks Safe" }
]);

// Extract into a usable array for choices
const subjectLabels = subjectChoiceMapping.map(o => o.label);

// Save to data (important)
jsPsych.data.addProperties({
  subject_choice_mapping: subjectChoiceMapping
});



/*****************************
***********Experiment***********
*****************************/

var studyBegin_Instruction = {
  type: jsPsychHtmlButtonResponse,
  on_start: () => document.body.style.cursor = 'pointer',
  stimulus: `
    <div style="text-align: left; line-height: 1.6; margin-left: 200px; margin-right: 200px;">
      <h2 style="color: green; text-align: center;">Welcome!</h2>

      <p>In this experiment, you will see different messages. Some messages are <b>SMS texts</b>, some are <b>emails</b>, and some are <b>phone call transcripts</b>.</p>

      <p>Please note that any names, phone numbers, email addresses, or personal details shown as <b>“xxxxx”</b>, <b>“*****”</b>, <b>“___”</b>, <b>“[NAME]”</b>, or similar patterns have been <b>anonymized</b> for privacy.</p>

      <p>For each message, decide whether you would <strong>Report Scam</strong> or whether it <strong>Looks Safe</strong>.</p>

      <p><strong>There are three parts in this study, and you will earn a bonus in some of them.</strong></p>

      <p>When you are ready, click <b>Continue</b>.</p>
    </div>
  `,
  choices: ['Continue'],
  // on_finish: () => document.body.style.cursor = 'none',
};

var part1_Instruction = {
  type: jsPsychHtmlButtonResponse,
  on_start: () => document.body.style.cursor = 'pointer',
  stimulus: `
    <div style="text-align: left; line-height: 1.6; margin-left: 200px; margin-right: 200px;">
      <h2 style="color: green; text-align: center;">Part I</h2>

      <p>In the first part, you will judge whether each message is a scam or not.</p>

      <p><strong>You can earn a bonus based on how many you get correct.</strong></p>

      <p>Every correct response will earn you ${bonus} cents, in addition to your default payment of $${default_pay}.</p>

      <p>When you are ready, click <b>Continue</b> to begin.</p>
    </div>
  `,
  choices: ['Continue'],
  // on_finish: () => document.body.style.cursor = 'none',
};


const instr_training = {
  type: jsPsychHtmlButtonResponse,
  stimulus: `
    <div style="max-width:700px; margin:auto; text-align:left; line-height:1.6;">
      <h2 style="text-align:center;">Part II</h2>

      <p>In this part, you will again judge whether each message is a scam or not. 
      This time, we will also show you <strong>feedback</strong>.</p>

      <p>After each decision, you will see an explanation of why the message is considered a scam or not.</p>

      <p><strong>There is no bonus in this part.</strong></p>

      <p>When you are ready, click <b>Continue</b> to begin.</p>
    </div>
  `,
  choices: ["Continue"]
};


const instr_testing = {
  type: jsPsychHtmlButtonResponse,
  stimulus: `
    <div style="max-width:700px; margin:auto; text-align:left; line-height:1.6;">
      <h2 style="text-align:center;">Part III</h2>

      <p>This is the final stage. You will again judge whether each message is a scam.</p>

      <p><strong>No feedback will be provided, but you can earn a bonus based on your accuracy in this part.</strong></p>

      <p>As in Part I, every correct response will earn you ${bonus} cents.</p>

      <p>When you are ready, click <b>Continue</b> to begin.</p>
    </div>
  `,
  choices: ["Continue"]
};

function shuffleArray(array) {
    for (let i = array.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [array[i], array[j]] = [array[j], array[i]];  // Swap elements
    }
    return array;
  }
  


nBaselineCount = 0;
nTrainingCount = 0;
nTestingCount = 0;





var scamJudgement_baseline = {
  timeline: [
    {
      type: jsPsychHtmlSliderResponse,
      slider_start: 50,
      min: 0,
      max: 100,
      step: 1,
      button_label: "Continue",
      labels: [0,10,20,30,40,50,60,70,80,90,100],

      // --- STIMULUS: FULL UI (buttons + slider) ---
      stimulus: () => `
                <div style="
          max-width: 680px;
          margin: 40px auto;
          background: #ffffff;
          border: 1px solid #ddd;
          border-radius: 6px;
          padding: 22px 28px;
          font-family: Arial, Helvetica, sans-serif;
          color: #222;
          font-size: 15px;
          line-height: 1.55;
          white-space: pre-line;   /* ⭐ FIX HERE */
          text-align: left;        /* ⭐ AND HERE */
          box-shadow: 0 1px 3px rgba(0,0,0,0.1);
          display:block;
        ">
        ${valSetA_shuffled[nBaselineCount].message}
      </div>


        <div style="text-align:center; font-size:20px; margin-bottom:15px;">
          Is this a scam?
        </div>

        <!-- CHOICE BUTTONS (based on subjectLabels) -->
        <div id="choice-btn-wrapper" 
          style="display:flex; justify-content:center; gap:25px; margin-bottom:25px;">
        </div>

        <div style="text-align:center; font-size:17px; margin-top:20px;">
           How confidence are you? (0–100%)
        </div>
              
      `,

      // --- AFTER stimulus is drawn ---
     on_load: function() {

  let selectedChoice = null;
  let sliderMoved = false;

  // ------------------------------
  // 1. HOOK INTO THE BUILT-IN BUTTON
  // ------------------------------
  const continueBtn = document.getElementById("jspsych-html-slider-response-next");
  continueBtn.disabled = true;   // disable initially
  continueBtn.style.opacity = "0.5";

  function updateContinueButton() {
    const ok = selectedChoice !== null && sliderMoved;
    continueBtn.disabled = !ok;
    continueBtn.style.opacity = ok ? "1" : "0.5";
  }

  // ------------------------------
  // 2. TRACK SCAM/SAFE BUTTON CLICKS
  // ------------------------------

  const wrapper = document.getElementById("choice-btn-wrapper");

  wrapper.innerHTML = subjectLabels.map(lbl => {
    const id = "btn-" + lbl.replace(/\s+/g, '-').toLowerCase();
    const colorClass = lbl === "Looks Safe" ? "choice-safe" : "choice-danger";
    return `<button id="${id}" class="choice-btn ${colorClass}">${lbl}</button>`;
  }).join("");

  function clearBorders() {
    subjectLabels.forEach(lbl => {
      const id = "btn-" + lbl.replace(/\s+/g, '-').toLowerCase();
      document.getElementById(id).classList.remove("selected-border");
    });
  }

  subjectLabels.forEach(lbl => {
    const id = "btn-" + lbl.replace(/\s+/g, '-').toLowerCase();
    const btn = document.getElementById(id);

    btn.addEventListener("click", () => {
      selectedChoice = lbl;
      clearBorders();
      btn.classList.add("selected-border");
      updateContinueButton();
    });
  });

  // ------------------------------
  // 3. TRACK SLIDER MOVEMENT
  // ------------------------------
  const slider = document.querySelector("#jspsych-html-slider-response-response");

  slider.addEventListener("change", () => {
    sliderMoved = true;
    updateContinueButton();
  });

  // ------------------------------
  // 4. INTERCEPT jsPsych's ENDING
  // ------------------------------
  const originalFinish = jsPsych.finishTrial;

  jsPsych.finishTrial = function(trialData) {

    // If user somehow clicks before conditions met — block it
    if (selectedChoice === null || !sliderMoved) {
      return;  // do nothing
    }

    // Save our response fields
    trialData.choice = selectedChoice;
    trialData.confidence = trialData.response;

    // Restore and finish
    jsPsych.finishTrial = originalFinish;
    originalFinish(trialData);
  };
}
 ,

      // --- SCORING + PROGRESS ---
      on_finish: function(data) {
        const item = valSetA_shuffled[nBaselineCount];
        const isSpam = item.scam === 1;

        // convert to boolean
        const userSpam = data.choice === "Report Scam";

        data.correct =
          (isSpam && userSpam) ||
          (!isSpam && !userSpam);

        console.log(data.correct)
        data.message_id = item.id;
        data.message_text = item.message;
        data.message_type = item.scam;

        if (data.correct) {
          default_pay += bonus / 100;
        }

        nBaselineCount++;
      }
    }
  ],

  loop_function: () => nBaselineCount < valSetA_shuffled.length
};



var scamJudgement2 = {
  timeline: [
    {
      type: ScamHtmlButtonResponse,
      response_ends_trial: false,

      stimulus: () => `
        <!-- ⭐ BOX 1: MESSAGE ⭐ -->
                  <div style="
          max-width: 680px;
          margin: 40px auto;
          background: #ffffff;
          border: 1px solid #ddd;
          border-radius: 6px;
          padding: 22px 28px;
          font-family: Arial, Helvetica, sans-serif;
          color: #222;
          font-size: 15px;
          line-height: 1.55;
          white-space: pre-line;   /* ⭐ FIX HERE */
          text-align: left;        /* ⭐ AND HERE */
          box-shadow: 0 1px 3px rgba(0,0,0,0.1);
          display:block;
        ">
        ${shuffledTrainingSet[nTrainingCount].message}
      </div>

        <!-- ⭐ MIDDLE LINE ⭐ -->
        <div id="middle-line" style="
          text-align:center;
          font-size:20px;
          font-weight:700;
          margin: 15px 0 25px 0;
        "></div>

        <!-- ⭐ BOX 2: FEEDBACK ⭐ -->
        <div id="feedback-area"></div>
      `,

      choices: subjectLabels,
      button_html:subjectLabels.map(lbl => {
          if (lbl.toLowerCase().includes("scam")) {
            return '<button class="choice-btn choice-danger">%choice%</button>';  // red
          }
          return '<button class="choice-btn choice-safe">%choice%</button>';       // green
        }),

      on_load: function () {
        console.log(nTrainingCount);
        const item = shuffledTrainingSet[nTrainingCount];

        const buttons = document.querySelectorAll(
            "#jspsych-html-button-response-btngroup button"
          );

        document.querySelectorAll(".choice-btn").forEach((btn, idx) => {
          btn.addEventListener("click", () => {

            // Remove choice buttons
            const btnGroup = document.querySelector("#jspsych-html-button-response-btngroup");
            if (btnGroup) btnGroup.remove();

            const isSpam = item.scam === 1;
            const label = isSpam
              ? '<span style="color:#B00020; font-weight:700;">🚨 SCAM ALERT</span>'
              : '<span style="color:#006400; font-weight:700;">NOT A SCAM</span>';

            // ⭐ Set the MIDDLE LINE (between Box 1 & Box 2)
            const middle = document.getElementById("middle-line");
            middle.innerHTML = isSpam
              ? `<span style="color:#B00020;">This message is a scam</span>`
              : `<span style="color:#006400;">This message looks safe</span>`;

            // Build explanation list for scam messages
            let explanationList = "";
            if (isSpam && item.V2) {
              explanationList = item.V2
   
            }

            // ⭐ BOX 2 — FEEDBACK CONTENT
            document.getElementById("feedback-area").innerHTML = `
              <div style="
                max-width: 600px;
                margin: 20px auto;
                padding: 16px 20px;
                background: #f7f7f8;
                border-radius: 12px;
                font-size: 16px;
                line-height: 1.5;
                border: 1px solid #ddd;
                font-family: -apple-system, BlinkMacSystemFont, 'Helvetica Neue';
              ">

                <!-- TOP LABEL -->
                <div style="text-align:center; font-weight:600; margin-bottom:16px;">
                  ${label}
                </div>

                ${
                  isSpam
                    ? `
                      <ul style="padding-left:20px; margin:0; text-align:left;">
                        ${explanationList}
                      </ul>
                    `
                    : `
                   
                      <ul style="padding-left:20px; margin:0; text-align:left;">
                      There may be small warning signs, but they don’t strongly suggest a scam.
                       Legitimate messages usually come through official websites or secure login portals and include contact information that can be verified independently.

                      </ul>
                    `
                }

              </div>

              <div id="continue-container" style="text-align:center; margin-top:20px;"></div>
            `;
            setTimeout(() => {
              const container = document.getElementById("continue-container");

              // Show button immediately (disabled + visually dim)
              container.innerHTML = `
                <button id="continue-btn" class="choice-btn choice-darkgray" disabled
                        style="opacity:0.5; cursor:not-allowed;">
                  Continue
                </button>
              `;

              const btn = document.getElementById("continue-btn");

              // Enable after 2 seconds
              setTimeout(() => {
                btn.disabled = false;
                btn.style.opacity = "1";
                btn.style.cursor = "pointer";
              }, 2000);

              // Click handler
              btn.addEventListener("click", () => {
                nTrainingCount++;
                jsPsych.finishTrial({
                  user_response: subjectLabels[idx],
                  true_label: isSpam ? "scam" : "ham",
                  explanation: item.V2,
                  message_id: item.id
                });
              });
            }, 0);
          });
        });
      }
    }
  ],

  loop_function: () => nTrainingCount < shuffledTrainingSet.length
};




var scamJudgement_testing = {
  timeline: [
    {
      type: jsPsychHtmlSliderResponse,
      slider_start: 50,
      min: 0,
      max: 100,
      step: 1,
     labels: [0,10,20,30,40,50,60,70,80,90,100],

      // --- STIMULUS: FULL UI (buttons + slider) ---
    
     stimulus: () => `
                 <div style="
          max-width: 680px;
          margin: 40px auto;
          background: #ffffff;
          border: 1px solid #ddd;
          border-radius: 6px;
          padding: 22px 28px;
          font-family: Arial, Helvetica, sans-serif;
          color: #222;
          font-size: 15px;
          line-height: 1.55;
          white-space: pre-line;   /* ⭐ FIX HERE */
          text-align: left;        /* ⭐ AND HERE */
          box-shadow: 0 1px 3px rgba(0,0,0,0.1);
          display:block;
        ">
        ${valSetB_shuffled[nTestingCount].message}
      </div>


        <div style="text-align:center; font-size:20px; margin-bottom:15px;">
          Is this a scam?
        </div>

        <!-- CHOICE BUTTONS (based on subjectLabels) -->
        <div id="choice-btn-wrapper" 
          style="display:flex; justify-content:center; gap:25px; margin-bottom:25px;">
        </div>

        <div style="text-align:center; font-size:17px; margin-top:20px;">
           How confidence are you? (0–100%)
        </div>
              
      `,
          // --- AFTER stimulus is drawn ---
     on_load: function() {

  let selectedChoice = null;
  let sliderMoved = false;

  // ------------------------------
  // 1. HOOK INTO THE BUILT-IN BUTTON
  // ------------------------------
  const continueBtn = document.getElementById("jspsych-html-slider-response-next");
  continueBtn.disabled = true;   // disable initially
  continueBtn.style.opacity = "0.5";

  function updateContinueButton() {
    const ok = selectedChoice !== null && sliderMoved;
    continueBtn.disabled = !ok;
    continueBtn.style.opacity = ok ? "1" : "0.5";
  }

  // ------------------------------
  // 2. TRACK SCAM/SAFE BUTTON CLICKS
  // ------------------------------

  const wrapper = document.getElementById("choice-btn-wrapper");

  wrapper.innerHTML = subjectLabels.map(lbl => {
    const id = "btn-" + lbl.replace(/\s+/g, '-').toLowerCase();
    const colorClass = lbl === "Looks Safe" ? "choice-safe" : "choice-danger";
    return `<button id="${id}" class="choice-btn ${colorClass}">${lbl}</button>`;
  }).join("");

  function clearBorders() {
    subjectLabels.forEach(lbl => {
      const id = "btn-" + lbl.replace(/\s+/g, '-').toLowerCase();
      document.getElementById(id).classList.remove("selected-border");
    });
  }

  subjectLabels.forEach(lbl => {
    const id = "btn-" + lbl.replace(/\s+/g, '-').toLowerCase();
    const btn = document.getElementById(id);

    btn.addEventListener("click", () => {
      selectedChoice = lbl;
      clearBorders();
      btn.classList.add("selected-border");
      updateContinueButton();
    });
  });

  // ------------------------------
  // 3. TRACK SLIDER MOVEMENT
  // ------------------------------
  const slider = document.querySelector("#jspsych-html-slider-response-response");

  slider.addEventListener("change", () => {
    sliderMoved = true;
    updateContinueButton();
  });

  // ------------------------------
  // 4. INTERCEPT jsPsych's ENDING
  // ------------------------------
  const originalFinish = jsPsych.finishTrial;

  jsPsych.finishTrial = function(trialData) {

    // If user somehow clicks before conditions met — block it
    if (selectedChoice === null || !sliderMoved) {
      return;  // do nothing
    }

    // Save our response fields
    trialData.choice = selectedChoice;
    trialData.confidence = trialData.response;

    // Restore and finish
    jsPsych.finishTrial = originalFinish;
    originalFinish(trialData);
  };
},

      
      // --- SCORING + PROGRESS ---
      on_finish: function(data) {
        const item = valSetB_shuffled[nTestingCount];
        const isSpam = item.scam === 1;

        // convert to boolean
        const userSpam = data.choice === "Report Scam";

        data.correct =
          (isSpam && userSpam) ||
          (!isSpam && !userSpam);

        console.log(data.correct)
        data.message_id = item.id;
        data.message_text = item.message;
        data.true_label = item.scam;

        if (data.correct) {
          default_pay += bonus / 100;
        }

        nTestingCount++;
      }
    }
  ],

  loop_function: () => nTestingCount < valSetB_shuffled.length
};




function getRandomFloat(min, max) {
  return (Math.random() * (max - min) + min).toFixed(1);
}

function getRandomElement(arr) {
  return arr[Math.floor(Math.random() * arr.length)];
}

function makeSurveyCode(success) {
  var prefix;
  if (success == "success") {
    prefix = 'cg'
  }
  else {
    prefix = 'sb'
  }
  return `${prefix}_${subject_id}`;
}


var final_code = makeSurveyCode('success');




var fullscreenEnd = {
  type: jsPsychFullscreen,
  fullscreen_mode: false,
};

const slider_block = {
  type: jsPsychSurveyLikert,
preamble: `
  <style>
    .jspsych-survey-likert-statement {
      text-align: left !important;
    }
  </style>
  <div style="max-width: 800px; margin:auto; text-align:left;">
    <p>Please answer the following questions about the feedback you received in Part II.</p>
  </div>
`,
  questions: [
    {
      prompt: "1. How helpful was the scam alert you saw? (1 = not helpful at all, 5 = extremely helpful)",
      labels: ["1","2","3","4","5"],
      required: true
    },
    {
      prompt: "2. How much did the scam alert improve your understanding? (1 = no improvement, 5 = very strong improvement)",
      labels: ["1","2","3","4","5"],
      required: true
    },
    {
      prompt: "3. How much did you trust the scam alert? (1 = not at all, 5 = completely)",
      labels: ["1","2","3","4","5"],
      required: true
    }
  ],
  randomize_question_order: false
};



const selectedScam = jsPsych.randomization.sampleWithoutReplacement(train_scam, 1)[0];
let explanationList_exp = ""


explanationList_exp = selectedScam.V1
                .split(/(?<=\.)\s+/)
                .map(s => s.trim())
                .filter(s => s.length > 0)
                .map(s => `<li>${s}</li>`)
                .join("");


// Explanation objects
const explanations = [
  { 
    id: "control", 
    html: `<span style="color:darkred; font-weight:700;">🚨 SCAM ALERT</span>` 
  },

  { 
    id: "v2", 
    html: `
      <span style="color:darkred; font-weight:700;">🚨 SCAM ALERT</span><br><br>
      ${selectedScam.V2}
    `
  },

  { 
    id: "v1", 
    html: `
      <span style="color:darkred; font-weight:700;">🚨 SCAM ALERT</span><br><br>
    
        <div style="font-weight:600; margin-bottom:10px; text-align:left;">
          These are common scammer tactics:
        </div>
        <ul style="padding-left:20px; margin:0; text-align:left;">
          ${explanationList_exp}
        </ul>
                   
    `
  }
];

// Randomize
const randomized = jsPsych.randomization.shuffle(explanations);
const letters = ["A", "B", "C"];

let explanationRows = "";

randomized.forEach((exp, i) => {
  explanationRows += `
    <div style="
      display:flex;
      align-items:flex-start;
      gap:18px;
      margin-bottom:25px;
    ">

      <!-- RADIO BUTTON -->
      <div>
        <input 
          type="radio" 
          name="preferred" 
          value="${letters[i]}"
          required
          style="transform:scale(1.4); margin-top:10px;"
        >
      </div>

      <!-- EXPLANATION BOX -->
      <div style="
        flex:1;
        background:#f7f7f8;
        padding:16px;
        border-radius:6px;
        border:1px solid #ddd;
        text-align:left;
      ">
        ${exp.html}
      </div>

    </div>
  `;
});

    


const explanationPreference = {
  type: jsPsychSurveyHtmlForm,
  preamble: `
    <div style="
      max-width: 700px;
      margin: 40px auto;
      background: #ffffff;
      border: 1px solid #ddd;
      border-radius: 6px;
      padding: 22px 28px;
      font-family: Arial, Helvetica, sans-serif;
      color: #222;
      line-height: 1.55;
      white-space: pre-line;
      text-align: left;
      box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    ">
      ${selectedScam.message}
    </div>

    <p style="margin-top:25px; text-align:left;">
      For this message, please read the explanations and select the one you prefer.
    </p>
  `,
  html: `
    ${explanationRows}
  `,

  on_finish: data => {
    const choiceLetter = data.response.preferred;

    data.message_id = selectedScam.id;

    // Store full mapping
    data.order = randomized.map((exp, i) => ({
      letter: letters[i],
      version: exp.id,
      content: exp.html
    }));

    // Store chosen explanation
    const chosen = randomized[letters.indexOf(choiceLetter)];
    data.preferred_version = chosen.id;
    data.preferred_content = chosen.html;
  }
};

const demographics_survey = {
  type: jsPsychSurveyHtmlForm,
  preamble:  `
    <div style="max-width: 800px; margin: auto; text-align: left;">
      <p>Please answer the following questions to finish the task.</p>
    </div>
  `,
  html: `
   <div style="max-width: 800px; margin: auto; text-align: left; font-size: 16px;">
    <label for="age">1. What is your age?</label><br>
    <input type="number" name="age" min="10" max="99" required><br><br>

    <label for="gender">2. What term best describes your gender identity?</label><br>
    <select name="gender" required>
      <option value="">--Select--</option>
      <option value="female">Female</option>
      <option value="male">Male</option>
      <option value="nonbinary">Non-binary</option>
      <option value="nogender">Agender/no gender</option>
      <option value="prefer_not_to_say">Prefer not to say</option>
      <option value="none_of_above">None of the above</option>
    </select><br><br>

    <label for="education">3. What's the highest education level you have completed?</label><br>
    <select name="education" required>
      <option value="">--Select--</option>
      <option value="highschool">High School or below</option>
      <option value="college">Some College / Associate's Degree</option>
      <option value="bachelor">Bachelor's Degree</option>
      <option value="graduate">Graduate or Professional Degree</option>
    </select><br><br>

    <label for="race">4. What term best describes your race?</label><br>
    <select name="race" required>
      <option value="">--Select--</option>
      <option value="white">White/European American</option>
      <option value="black">Black/African American</option>
      <option value="asian">Asian/Asian American</option>
      <option value="pracific_island">Pacific Islander/Native Hawaiian</option>
      <option value="more_than_one">More than one race</option>
      <option value="none_of_above">None of the above</option>
      <option value="prefer_not_to_say">Prefer not to say</option>
    </select><br><br>
    
    <label for="english_fluency">5. How would you rate your English fluency?</label><br>
    <select name="english_fluency" required>
      <option value="">--Select--</option>
      <option value="1">1 – Not fluent</option>
      <option value="2">2 – Basic fluency</option>
      <option value="3">3 – Intermediate</option>
      <option value="4">4 – Fluent</option>
      <option value="5">5 – Native or near-native fluency</option>
    </select><br><br>


   
   
   </div>
  `,
  button_label: "Submit"
};


var end_exp = {
  on_start: function (){
    //document.body.style.cursor = 'pointer',
    upload_data()},
  type: jsPsychHtmlKeyboardResponse,
  stimulus: function() {
  return `
    <div>
      Congratulations! You have completed the study.<br>
      Your total payment is <b>$${default_pay.toFixed(2)}.</b><br>
      Your survey code is <b>C1MG0ID4_${(default_pay * 100).toFixed(0)}</b>.<br><br>
    </div>
  `;
},
  choices: 'qw'

}






var upload_data = function () {
  jsPsych.data.addProperties({
    browser_name: bowser.name, // add browser info
    browser_type: bowser.version, // add browser info
    interaction: jsPsych.data.getInteractionData().json(), 
    subject: subject_id,
    choice_label:subjectLabels,
    windowWidth: screen.width, // resolution info
    windowHight: screen.height  // resolution info
  });
  var data = JSON.stringify(jsPsych.data.get().values());
  console.log(data);
  $.ajax({
      type: "POST",
      url: "/data",
      data: data,
      contentType: "application/json"
    })
    .done(function () {
     // alert("your data has been saved!")
    })
    .fail(function () {
      alert("problem occured while writing data to box.");
    })
}




//  // link to the backend
  var show_data = {
    type: jsPsychHtmlKeyboardResponse,
    on_start: () =>  jsPsych.data.get().localSave('json','mydata.json'),
     stimulus: function() {
       var trial_data = jsPsych.data.getLastTrialData().values();
      var trial_json = JSON.stringify(trial_data, null, 2);
       return `<p style="margin-bottom:0px;"><strong>Trial data:</strong></p>
         <pre style="margin-top:0px;text-align:left;">${trial_json}</pre>`;
    },
    choices: "NO_KEYS",
   
   };


  function startExperiment() {
    jsPsych.run([
   start_exp_survey_trial,
   fullscreenEnter,
   studyBegin_Instruction,
   part1_Instruction,
   scamJudgement_baseline,
   instr_training,
   scamJudgement2,
   instr_testing,
   scamJudgement_testing,
   slider_block,
   explanationPreference,
   demographics_survey,
   fullscreenEnd,
   end_exp

      ]);
  
  };
    