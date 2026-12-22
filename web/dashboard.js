"use strict";
const $ = id => document.getElementById(id);
const D = JSON.parse($("data").textContent);
const names = {baseline:"Logistic regression",lstm:"BiLSTM",bert:"DistilBERT",rule:"Link rule"};
const keys = ["baseline","lstm","bert"], both="_updated_synth";
const colors = ["#80b6ff","#b19bff","#5de6cf"];
const setups = {"":"Historical only","_synth":"+ Legitimate texts","_updated":"+ 2022 scams",[both]:"+ Both additions"};
const tabs = {analyzer:"Analyzer",results:"Model results",shift:"Data shift",lab:"Link lab",methods:"Methods"};
const paths = {
  analyzer:"M8 3H4v4m12-4h4v4M4 17v4h4m12-4v4h-4M3 12h18M8 8h8m-8 8h8",
  results:"M4 4v16h16M9 16v-5m5 5V5m5 11V8",
  shift:"M3 16l6-6 4 4 8-9m-6 0h6v6",
  lab:"M9 3h6m-5 0v7L4 20q0 1 1 1h14q1 0 1-1l-6-10V3M8 14h8",
  methods:"M12 6C9 4 5 4 2 5v14q5-2 10 0 5-2 10 0V5q-5-1-10 1v13",
  sms:"M21 15a3 3 0 0 1-3 3H9l-6 4V6a3 3 0 0 1 3-3h12a3 3 0 0 1 3 3ZM8 9h8m-8 4h5",
  pulse:"M2 12h5l3-8 4 16 3-8h5",right:"M4 12h16m-6-6 6 6-6 6",
  lock:"M6 10h12v11H6zM8 10V7a4 4 0 1 1 8 0v3m-4 5v2",
  info:"M22 12A10 10 0 1 1 2 12a10 10 0 1 1 20 0m-10-1v5m0-9v.2",
  words:"m5 16 10-12 5 4L10 20H4l1-4Zm2-2 5 4m2 2h7",
  clear:"M5 5l14 14M5 19 19 5",link:"M10 13a5 5 0 0 0 7 0l3-3a5 5 0 0 0-7-7l-2 2M14 11a5 5 0 0 0-7 0l-3 3a5 5 0 0 0 7 7l2-2"
};
const icon=(k,size=18)=>`<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" aria-hidden="true" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[k]}"/></svg>`;
const esc=s=>String(s).replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;");
const pct=x=>(100*x).toFixed(1)+"%";
const scoreText=x=>x>.999?">99.9%":x<.001?"<0.1%":pct(x);
const title=(i,t)=>`<div class="label">${icon(i,21)}<h2>${t}</h2></div>`;
const hero=(h,p,extra="")=>`<div class="between hero"><div><h1>${h}</h1><p>${p}</p></div>${extra}</div>`;
const bar=(x,c)=>`<div class="meter"><i style="width:${100*x}%;--color:${c}"></i></div>`;
const note=s=>`<div class="note">${icon("info",15)}<span>${s}</span></div>`;
const seg=(id,opts,selected,small=false)=>`<div class="segment ${small?"small":""}" id="${id}">${Object.entries(opts).map(([k,v])=>`<button data-value="${k}" class="${k===selected?"on":""}" aria-pressed="${k===selected}">${v}</button>`).join("")}</div>`;
const select=(id,opts,val,label)=>`<select aria-label="${label}" id="${id}">${Object.entries(opts).map(([k,v])=>`<option value="${k}" ${k===val?"selected":""}>${v}</option>`).join("")}</select>`;
const table=(headers,rows)=>`<div class="overflow"><table><thead><tr>${headers.map(x=>`<th>${x}</th>`).join("")}</tr></thead><tbody>${rows.map(row=>`<tr>${row.map(x=>`<td>${x}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
function bind(id,fn){
  $(id).onclick=e=>{const b=e.target.closest("button"); if(b)fn(b.dataset.value)};
}
const modelNames=Object.fromEntries(keys.map(k=>[k,names[k]]));
const modelsSwitch=()=>seg("training",{"":"Historical", [both]:"Updated"},suffix);
let local={}, suffix=both, setup=both, selection=D.presets[0], model="bert", shown=0, entries=[], request=0;
// Short redacted versions of the five featured synthetic cases. Scores refer
// to the original study inputs. Other messages are represented by category and ID.
const samples = {
  13:"USPS Informed Delivery: your item could not be delivered because the house number is missing. Confirm your address: [link]",
  84:"You have unclaimed rewards points worth [amount] that expire today. Redeem them now: [link]",
  100:"Hi Mom, I dropped my phone in the toilet, this is my new number. Can you text me on WhatsApp? I need help paying a bill today.",
  139:"Reminder: Your appointment with Dr. [name] is tomorrow, [month] [day] at [time] PM. Reply C to confirm or R to reschedule.",
  110:"Running 10 min late, grab us a table"
};
for(const r of D.records){
  r.text=samples[r.id] || ("Recorded sample #"+(r.id+1)+" · "+r.category.replaceAll("_"," "));
  if(r.after)r.edited=r.text.replace(" [link]","");
}
// A made-up normal text with a link. It is not one of the 219 test messages.
const LINKED="linked", example=D.linked_normal.example;
const linkedCase={id:LINKED,label:0,text:example.text,edited:example.edited};
const find=i=>i===LINKED?linkedCase:D.records[i];
let currentText=D.records[selection].text;
// The web service is explicitly enabled only on the published dashboard.
const hosted = location.origin==="https://ryvey.github.io" ? document.querySelector('meta[name="scamscope-api"]')?.content || "" : "";
const isLive=()=>Boolean(hosted)||local[suffix]?.length>0;
let pending=null;
let readyUntil=0;
const privacy="Analyze sends your text to ScamScope on Render. Use fictional or redacted text only.";
function cancelPending(){
  if(pending)pending.abort();
  pending=null;
}
async function ensureReady(options,signal){
  if(Date.now()<readyUntil)return;
  for(let n=0;n<18 && !signal.aborted;n++){
    try{
      const res=await fetch(hosted+"/api/status",options);
      if(res.ok){
        const status=await res.json();
        if(keys.every(k=>status[suffix]?.includes(k))){
          readyUntil=Date.now()+120000;
          return;
        }
      }
    }catch{if(signal.aborted)throw Error()}
    await new Promise(resolve=>setTimeout(resolve,3500));
  }
  throw Error();
}
function validPredictions(rows,text){
  return Array.isArray(rows)&&[1,2].includes(rows.length)&&rows[0]?.text===text&&rows.every(row=>{
    if(typeof row?.text!=="string"||!row.models)return false;
    const models=Object.keys(row.models);
    return models.length>0&&(!hosted||models.length===keys.length)&&models.every(k=>{
      const item=row.models[k];
      return keys.includes(k)&&Number.isFinite(item?.score)&&item.score>=0&&item.score<=1&&
        (!item.effects||(Array.isArray(item.effects)&&item.effects.every(Number.isFinite)));
    });
  });
}

function showMode(){
  $("status").innerHTML=hosted?"Online analyzer":isLive()?`${local[suffix].length} local model${local[suffix].length>1?"s":""}`:"Offline demo";
  $("infoText").innerHTML=`<p>The six sample buttons show recorded scores and word explanations. The case browser lists results by ID for all 219 synthetic examples. Saved results use the original study checkpoints.</p><p>${hosted?privacy+" The server uses all three trained models. This app does not save submitted messages. The first request may take about a minute.":isLive()?"Custom messages use the available models on this computer. The app does not save your messages.":"New messages use a URL rule offline. Start the Python server with trained checkpoints for live model inference."}</p><p>Scores are uncalibrated. A low score does not verify the sender. Use fictional or redacted messages only.</p>`;
}
$("status").onclick=()=>$("info").showModal();

// The public file keeps all learned models on the Python server.
function ruleOnly(text){
  const linked=/(?:https?:\/\/|www\.|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,}\b)/i.test(text);
  $("result").innerHTML=title("link","Offline link rule")+
    '<div class="pad"><h2>'+(linked?"Web address detected":"No web address detected")+'</h2></div>'+
    '<p class="pad">This rule only checks for links. It cannot determine whether a message is safe.</p>'+
    '<p class="pad">Choose a sample to compare all three recorded model outputs, or start the Python server with local checkpoints to analyze new messages.</p>';
}
function stored(record){
  if(record.id===LINKED)return [record.text,record.edited].map((text,i)=>({text,
    models:Object.fromEntries(keys.map(k=>[k,example.scores[i][k+suffix]]))}));
  const item=(text,scores,id)=>({text,models:Object.fromEntries(keys.map(k=>{
    const key=k+suffix;
    return [k,D.cases[id]?.[key]||{score:scores[key]}];
  }))});
  return [item(record.text,record.scores,record.id),...(record.edited?[item(record.edited,record.after,record.id+"_edited")]:[])];
}
function analyzer(){
  const labels=["Delivery","Rewards","Family","Appointment","Personal"];
  const chips=[...labels.map((s,j)=>[D.presets[j],s]),[LINKED,"Normal text + link"]];
  $("page").innerHTML=hero("Message analyzer","See how three classifiers read the same text message.",modelsSwitch())+`
  <div class="grid">
    <section class="card">
      <div class="between">${title("sms","Text message")}<button class="subtle" id="clear">${icon("clear",14)} Clear</button></div>
      <div class="input"><textarea id="message" rows="4" maxlength="600" aria-label="Text message" placeholder="Type or paste a redacted SMS here…"></textarea>
        <div class="between tiny"><span class="label">${icon("lock",14)} ${hosted?"Use fictional texts only":"Processed locally"}</span><span id="counter"></span></div>
      </div>
      <h3 class="pad tiny">Saved samples · scam texts are redacted</h3>
      <div id="examples" class="presets">${chips.map(([id,s])=>`<button class="chip" data-value="${id}">${s}</button>`).join("")}</div>
      ${hosted?'<p class="cloud-note">Analyze sends your text to our Python server on Render. Leave out names, codes and personal details.</p>':""}
      <button id="run" class="primary">${icon("analyzer",20)} Analyze message</button>
      <div id="error" role="alert"></div>
    </section>
    <section class="card result" id="result" aria-live="polite"></section>
  </div><div id="detail"></div>`;
  $("message").value=currentText;
  $("message").oninput=()=>{currentText=$("message").value;invalidate()};
  $("clear").onclick=()=>{currentText=$("message").value="";invalidate();$("message").focus()};
  $("run").onclick=()=>run();
  $("message").onkeydown=e=>{if((e.ctrlKey||e.metaKey)&&e.key==="Enter"&&!$("run").disabled)run()};
  bind("examples",id=>{currentText=$("message").value=find(id).text;run()});
  bind("training",v=>{suffix=v;showMode();analyzer()});
  // Changing tabs or the training setup must never submit a draft.
  if(currentText.trim()&&(!hosted||currentText.trim()===linkedCase.text||D.records.some(r=>r.text===currentText.trim())))run();
  else invalidate();
}
function invalidate(){
  cancelPending();
  request++; shown=0; entries=[];
  selection=currentText.trim()===linkedCase.text?LINKED:D.records.findIndex(r=>r.text===currentText.trim());
  $("counter").textContent=currentText.length+" / 600";
  $("error").textContent="";
  $("run").disabled=!currentText.trim();
  $("result").innerHTML=title("pulse","Model verdict")+`<p class="empty">${selection===-1&&!isLive()?"Offline mode checks new texts for links. Choose a sample to compare all three models.":"Analyze a message to compare predictions."}</p>`;
  $("detail").innerHTML="";
  for(const b of $("examples").children)b.classList.toggle("on",b.dataset.value===String(selection));
}
async function run(){
  invalidate();
  const text=currentText.trim(), id=request;
  if(!text || text.length>600 || text.split(/\s+/).length>80){
    $("error").innerHTML='<div class="live-error">Enter 1–600 characters, up to 80 words.</div>';return;
  }
  if(selection!==-1) entries=stored(find(selection));
  else if(!isLive()) return ruleOnly(text);
  else{
    $("run").disabled=true;
    const controller=pending=new AbortController(), signal=controller.signal;
    const timeout=setTimeout(()=>controller.abort(),hosted?105000:90000);
    const options={signal,cache:"no-store",credentials:"omit",redirect:"error",referrerPolicy:"no-referrer"};
    let busy=false;
    try{
      if(hosted){
        $("result").innerHTML='<p class="empty">Connecting to the three models… The server may take about a minute to wake up.</p>';
        await ensureReady(options,signal);
        if(id!==request)return;
        if(signal.aborted)throw Error();
      }
      $("result").innerHTML='<p class="empty">Scoring your message…</p>';
      const res=await fetch(hosted+"/api/analyze",{...options,method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({text,suffix})});
      busy=res.status===429;
      if(!res.ok)throw Error();
      const data=await res.json();
      if(id!==request)return;
      if(!validPredictions(data,text))throw Error();
      entries=data;
    }catch{
      if(id!==request)return;
      readyUntil=0;
      $("error").innerHTML='<div class="live-error">'+(busy?"The server is busy. Try again in a few seconds.":"Could not reach the models. Select Analyze again to retry.")+'</div>';
      $("result").innerHTML=title("pulse","No prediction")+`<p class="empty">Your text is still here. You can also select a saved example to explore recorded predictions.</p>`;
      return;
    }finally{
      clearTimeout(timeout);
      if(id===request){pending=null;$("run").disabled=false}
    }
  }
  showResult();
}
function showResult(){
  const {models,text}=entries[shown], ids=Object.keys(models), n=ids.length;
  if(!ids.includes(model))model=ids[0];
  const hits=ids.filter(k=>models[k].score>=.5).length;
  const tone=hits===n?"var(--rose)":hits?"var(--amber)":"var(--accent)";
  const sample=find(selection), wrong=sample&&Boolean(sample.label)!==(hits>n/2);
  const verdict=hits===n?"Likely scam":hits?"Models disagree":"No flags";
  const caution=wrong?(sample.label?"The majority missed this simulated scam. A low score cannot establish who sent it.":"Most models flagged this legitimate example. This is a false alarm."):
    hits?"Verify the sender independently before acting on the message.":"A low score does not verify the sender or make a message safe.";
  const badge=sample?"Saved · "+(sample.label?"Scam":"Legitimate"):n===1&&ids[0]==="baseline"?"Baseline only":"Live inference";
  $("result").innerHTML=`<div class="between">${title("pulse","Model verdict")}<span class="badge">${badge}</span></div>
    <div class="verdict"><div class="ring">
    <svg viewBox="0 0 120 120" fill="none" aria-hidden="true"><circle cx="60" cy="60" r="50" stroke="#28374a" stroke-width="9"/>
    ${ids.map((k,i)=>`<circle cx="60" cy="60" r="50" stroke="${models[k].score>=.5?tone:"#344960"}" stroke-width="9" pathLength="360" stroke-dasharray="${360/n-11} 360" stroke-linecap="round" transform="rotate(${i*360/n-84} 60 60)"/>`).join("")}</svg>
    <b>${hits}<small>/${n}</small></b></div>
    <div><div class="eyebrow">Models flagging ${shown?"edited text":"message"}</div><h2 style="color:${tone}">${verdict}</h2><p>${caution}</p></div></div>
    <hr class="sep"><div class="between"><h3>Scam scores</h3><small>Threshold 50%</small></div>
    <div class="scores">${ids.map(k=>`<div class="score"><span>${names[k]}</span>${bar(models[k].score,colors[keys.indexOf(k)])}<span class="num">${scoreText(models[k].score)}</span></div>`).join("")}</div>
    ${note("Scores reflect model output, not verified probabilities of fraud.")}`;
  const effects=models[model].effects;
  const peak=Math.max(.5,...(effects||[]).map(Math.abs));
  let i=0;
  const marked=esc(text).replace(/\S+/g,w=>{
    if(!effects||i>=effects.length)return w;
    const val=effects[i++], color=val>=0?"255,101,125":"43,220,189";
    return `<mark title="Log-odds change: ${val.toFixed(2)}" style="background:rgba(${color},${.68*Math.abs(val)/peak})">${w}</mark>`;
  });
  $("detail").innerHTML=`<section class="card gap">
    <div class="between">${title("words",effects?"Word impact":"Message detail")}${effects&&n>1?seg("explain",Object.fromEntries(ids.map(k=>[k,k==="baseline"?"Logistic":names[k]])),model,true):names[model]}</div>
    <div class="impact">${marked}</div>
    <div class="between pad">${effects?'<div class="legend"><span><i class="scale" style="background:var(--rose)"></i> Toward scam</span><span><i class="scale" style="background:var(--accent)"></i> Away from scam</span></div>':`<small>${selection===-1?"Live scores. Word impact is available for the six saved examples.":"Only case IDs and scores are shown outside the five featured samples."}</small>`}
    ${entries.length===2?`<button class="ghost" id="edit">${icon("link",16)} ${shown?"Restore link":"Show scores without link"}</button>`:""}</div>
    ${effects?'<p class="note pad">Each color shows how the score shifts when one word is omitted. Intensity is relative within this message.</p>':""}
    ${shown?`<div class="pad">${table(["Model","Original","Edited","Change"],ids.map(k=>[names[k],scoreText(entries[0].models[k].score),scoreText(models[k].score),((models[k].score-entries[0].models[k].score)*100).toFixed(1)+" pp"]))}</div>`:""}
    <div class="between mini"><p class="note">${suffix?"Updated training includes 2022 phishing texts and synthetic legitimate messages.":"Historical training uses the UCI SMS Spam Collection alone."}</p><a href="#lab" class="textlink">Explore link tests ${icon("right",16)}</a></div></section>`;
  if($("explain"))bind("explain",v=>{model=v;showResult()});
  if($("edit"))$("edit").onclick=()=>{shown=1-shown;showResult();$("result").scrollIntoView({block:"nearest"})};
}

function chart(lines,xlabel,ylabel,epochs=false){
  const x=v=>55+v*414, y=v=>235-v*213;
  const ticks=[0,.25,.5,.75,1];
  return `<svg class="chart" role="img" aria-label="${ylabel} by ${xlabel}" viewBox="0 0 490 290">
    ${ticks.map(t=>`<path class="gridline" d="M55 ${y(t)}H469"/><text x="45" y="${y(t)+4}" text-anchor="end">${Math.round(t*100)}%</text>`).join("")}
    ${(epochs?[1,3,5,7,10]:ticks).map(t=>`<text x="${x(epochs?(t-1)/9:t)}" y="255" text-anchor="middle">${epochs?t:t*100+"%"}</text>`).join("")}
    <text x="260" y="282" text-anchor="middle">${xlabel}</text>
    ${epochs?"":'<path d="M55 235L469 22" stroke="#52627c" stroke-dasharray="5 4"/>'}
    ${lines.map(([k,points])=>`<polyline points="${points.map(([a,b])=>[x(a),y(b)].join(",")).join(" ")}" fill="none" stroke="${colors[keys.indexOf(k)]}" stroke-width="2.5"/>`).join("")}
  </svg><div class="legend">${lines.map(([k])=>`<span><i class="dot" style="color:${colors[keys.indexOf(k)]}"></i>${names[k]}</span>`).join("")}</div>`;
}
let threshold=50, matrixModel="bert", split="test_2026";
function results(){
  const data=D.sets[split], sample=data.rule;
  const sets={test_2026:"Synthetic · 2026 style",test_old:"UCI · historical",test_2023:"Gateway · 2023"};
  const options=select("setup",setups,setup,"Training additions");
  $("page").innerHTML=hero("Model results","Compare a simple link rule with three trained classifiers.",options)+`
    <section class="card"><div class="between">${title("results","Performance at 50%")}${select("split",sets,split,"Test set")}</div>
    ${table(["Classifier","Caught","Recall","False alarms","Precision","F1","ROC AUC"],[...keys,"rule"].map(k=>{
      const r=data[k==="rule"?k:k+setup];
      return [names[k],r.tp+" / "+r.positive,pct(r.recall),r.roc?pct(r.false_alarm_rate):"—",r.roc?pct(r.precision):"—",r.roc?r.f1.toFixed(3):"—",r.roc?r.roc_auc.toFixed(3):"—"];
    }))}<div class="mini">${note(sample.roc?`${sample.n} messages · ${sample.positive} positives. Scores use single checkpoints. The link rule flags any URL or domain match.`:`All ${sample.n} gateway texts are positive and contain a web address. Only recall is informative here.`)}</div></section>
    <div class="grid gap"><section class="card"><div class="between">${title("shift",sample.roc?"ROC curves":"Recall by model")}</div>
    ${sample.roc?`<small>True positive rate</small>${chart(keys.map(k=>[k,data[k+setup].roc]),"False positive rate","True positive rate")}`:
      keys.map((k,i)=>`<div class="pad"><div class="between"><span>${names[k]}</span>${pct(data[k+setup].recall)}</div>${bar(data[k+setup].recall,colors[i])}</div>`).join("")}</section>
    <section class="card"><div class="between">${title("lab","Threshold lab")}${select("matrixModel",modelNames,matrixModel,"Confusion matrix model")}</div>
    <p>Explore the 219 synthetic messages. This control only changes the matrix below.</p>
    <div class="between pad"><label for="threshold">Decision threshold</label><b class="loud" id="val"></b></div>
    <input type="range" id="threshold" min="1" max="99" value="${threshold}"><div class="matrix pad" id="matrix"></div>
    <div class="between pad"><small id="f1"></small><button class="textlink" id="reset">Reset to 50%</button></div></section></div>
    <section class="card gap"><div class="between">${title("sms","Inspect synthetic messages")}${select("filter",{miss:"Missed scams",false:"False alarms",all:"All cases"},"miss","Filter cases")}</div>
    <p class="note">Uses the model and threshold above. Select a case to compare historical or updated models in the analyzer at 50%.</p><div class="pad" id="rows"></div></section>`;
  $("setup").onchange=e=>{setup=e.target.value;results()};
  $("split").onchange=e=>{split=e.target.value;results()};
  $("matrixModel").onchange=e=>{matrixModel=e.target.value;matrix()};
  $("threshold").oninput=e=>{threshold=+e.target.value;matrix()};
  $("reset").onclick=()=>{threshold=50;$("threshold").value=50;matrix()};
  $("filter").onchange=matrix;
  matrix();
}
function matrix(){
  const c=[0,0,0,0], filter=$("filter").value, rows=[];
  D.records.forEach((r,i)=>{
    const p=r.scores[matrixModel+setup], yes=p>=threshold/100;
    const cell=(r.label?0:2)+(yes?0:1);
    c[cell]++;
    if(filter==="all"||cell===(filter==="miss"?1:2))
      rows.push(`<button class="browse" data-value="${i}"><span>${esc(r.text)}</span><small>${scoreText(p)}</small>${icon("right",16)}</button>`);
  });
  $("val").textContent=threshold+"%";
  $("matrix").innerHTML=c.map((n,i)=>`<div class="tile ${i===1||i===2?"bad":""}"><strong>${n}</strong><small>${["Caught scams","Missed scams","False alarms","Correctly cleared"][i]}</small></div>`).join("");
  $("f1").textContent="F1 "+(2*c[0]/(2*c[0]+c[1]+c[2])).toFixed(3);
  $("rows").innerHTML=rows.join("")||"<p>No cases in this group.</p>";
  bind("rows",i=>{currentText=D.records[i].text;location.hash="analyzer"});
}
function shift(){
  const data=D.sets;
  $("page").innerHTML=hero("Data shift","Compare sources, training choices and the messages models miss.",select("setup",setups,setup,"Training additions"))+`
    <section class="split">${Object.values(data).map((set,j)=>`<div class="card"><div class="eyebrow">${["Historical · UCI","2023 · Gateway","2026 style · Synthetic"][j]}</div>
    <h3>${set.rule.positive} ${j?"scams":"spam texts"} · recall</h3>
    ${keys.map((k,i)=>`<div class="pad"><div class="between"><span>${names[k]}</span><b>${pct(set[k+setup].recall)}</b></div>${bar(set[k+setup].recall,colors[i])}</div>`).join("")}</div>`).join("")}</section>
    <div class="mini">${note("Time, collection method and label definitions all change across sources. These comparisons cannot isolate a time trend.")}</div>
    <div class="grid gap"><section class="card"><div class="between">${title("results","Training choices")}${select("family",modelNames,matrixModel,"Training comparison model")}</div>
    <p class="note">Synthetic test set · one checkpoint per setup</p>
    ${table(["Training","Recall","False alarms","F1"],Object.entries(setups).map(([s,title])=>{
      const m=data.test_2026[matrixModel+s];return [title,pct(m.recall),pct(m.false_alarm_rate),m.f1.toFixed(3)];
    }))}
    <div class="mini">${note("Both additions means 1,113 gateway phishing texts and 120 synthetic legitimate texts added to historical training.")}</div></section>
    <section class="card"><div class="between">${title("pulse","Validation F1 by epoch")}</div>
    ${chart(["lstm","bert"].map(k=>[k,D.history[k+setup].map(h=>[(h.epoch-1)/9,h.val_f1])]),"Epoch · historical validation","F1",true)}</section></div>
    <section class="card gap"><div class="between">${title("sms","Scams caught by category")}<small>2026-style synthetic examples</small></div>
    ${table(["Category","Count",...keys.map(k=>names[k])],[...new Set(D.records.filter(r=>r.label).map(r=>r.category))].sort().map(cat=>{
      const subset=D.records.filter(r=>r.category===cat&&r.label);
      return [cat.replaceAll("_"," "),subset.length,...keys.map(k=>{
        const frac=subset.filter(r=>r.scores[k+setup]>=.5).length/subset.length;
        return `<span class="${frac<.5?"warn":"loud"}">${pct(frac)}</span>`;
      })];
    }))}<div class="mini">${note("Small groups are illustrative. Some opening messages are ambiguous without the rest of the conversation.")}</div></section>`;
  $("setup").onchange=e=>{setup=e.target.value;shift()};
  $("family").onchange=e=>{matrixModel=e.target.value;shift()};
}
function linkedNormal(){
  const L=D.linked_normal, avg=(rows,k)=>rows.reduce((s,r)=>s+r[k],0)/rows.length;
  const runs=(m,arm)=>L.runs.filter(r=>r.model===m&&r.arm===arm);
  const cell=(m,k)=>["updated","plus_linked_normal"].map(arm=>avg(runs(m,arm),k)).map(x=>Number.isInteger(x)?x:x.toFixed(1)).join(" → ");
  return `<section class="card gap prose"><div class="label">${icon("link",21)}<h2>Do normal texts with links get flagged?</h2></div>
    <p>Only 2 of the 110 normal texts in the main test match the link rule, so that test could not show this problem. These are ${L.n} new made-up normal texts, and every one has a link.</p>
    ${table(["Classifier","Wrongly flagged","Link removed"],keys.map(k=>{
      const r=L.saved[k+suffix];return [names[k],`<span class="warn">${r.flagged} / ${L.n}</span>`,`${r.removed} / ${L.n}`];
    }))}
    <h3>Does adding normal texts with links to the training data help?</h3>
    <p>Each model was trained again on the updated data, with and without 60 other normal texts that have links. Averages use ${runs("lstm","updated").length} BiLSTM seeds and ${runs("bert","updated").length} DistilBERT seeds.</p>
    ${table(["Classifier","Normal texts flagged / "+L.n,"Linked scams caught / 66","Caught, link removed / 66","All scams caught (%)"],keys.map(k=>[names[k],cell(k,"linked_normal_flagged"),cell(k,"linked_scams_caught"),cell(k,"edited_scams_caught"),
      ["updated","plus_linked_normal"].map(arm=>(100*avg(runs(k,arm),"recall")).toFixed(1)).join(" → ")]))}
    <div class="mini">${note("Each cell shows before → after. False alarms fall, but scams without links stay hard to catch. The same LLM wrote both sets of normal texts, so real messages may be harder. The analyzer still uses the original updated models.")}</div></section>`;
}
function lab(){
  const avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
  const arms=["intact","remove_half"].map(a=>D.trials.filter(r=>r.arm===a));
  $("page").innerHTML=hero("Link lab","What changes when a web address disappears from the same message?",modelsSwitch())+`
    <div class="split">${keys.map((k,i)=>{
      const r=D.links[k+suffix];
      return `<section class="card"><h2 style="color:${colors[i]}">${names[k]}</h2>
        <div class="stress"><div><small>Original</small><strong>${r.before}/${r.n}</strong>${bar(r.before/r.n,colors[i])}</div>${icon("right")}<div><small>Link removed</small><strong>${r.after}/${r.n}</strong>${bar(r.after/r.n,colors[i])}</div></div>
        <b class="red">${(100*r.delta).toFixed(1)} percentage points</b><p class="tiny">95% interval &nbsp; ${r.ci.map(x=>(100*x).toFixed(1)).join(" to ")} pp</p></section>`;
    }).join("")}</div>
    <div class="between mini">${note("Scams caught out of 66 linked synthetic positives. Intervals use 10,000 paired bootstrap samples at a fixed 50% threshold.")}<button class="textlink" id="try">Try a delivery example ${icon("right",16)}</button></div>
    ${linkedNormal()}
    <section class="card gap prose"><div class="label">${icon("lab",21)}<h2>Can training with fewer links help?</h2></div>
    <p>Ten new BiLSTM runs compare five matched seeds. For each seed, one model trains on intact messages. The other sees the same data with links removed from 556 of the 1,113 gateway training texts.</p>
    ${table(["Metric","Intact training","Fewer links","Difference"],Object.entries({linked_recall:"Linked recall",stripped_recall:"Edited recall",recall:"Full-set recall",false_alarm_rate:"False alarms",f1:"Full-set F1"}).map(([k,label])=>{
      const [a,b]=arms.map(group=>avg(group,k)), f=k==="f1"?x=>x.toFixed(3):pct;
      return [label,f(a),f(b),(b>a?"+":"")+(k==="f1"?f(b-a):((b-a)*100).toFixed(1)+" pp")];
    }))}
    <div class="mini">${note("The edited pairs reuse synthetic test messages. This exploratory test measures sensitivity to deletion. It cannot establish field performance or identify the only feature learned.")}</div>
    <details class="pad"><summary>View all five matched seeds</summary>${table(["Seed","Edited recall · intact","Edited recall · fewer links","False alarms · intact","False alarms · fewer links"],arms[0].map((a,i)=>[a.seed,pct(a.stripped_recall),pct(arms[1][i].stripped_recall),pct(a.false_alarm_rate),pct(arms[1][i].false_alarm_rate)]))}</details></section>`;
  bind("training",v=>{suffix=v;showMode();lab()});
  $("try").onclick=()=>{currentText=D.records[D.presets[0]].text;location.hash="analyzer"};
}
function methods(){
  $("page").innerHTML=hero("Methods & sources","How the experiment was built and what the results can support.")+`
    <div class="grid"><section class="card prose">${title("methods","Dataset design")}
    <h3>Historical SMS</h3><p>The <a href="https://archive.ics.uci.edu/dataset/228/sms+spam+collection">UCI collection</a> includes spam and ordinary messages from several sources. Deduplication leaves 5,169 messages. A stratified split assigns 3,618 to training, 775 to validation and 776 to testing.</p>
    <h3>Gateway phishing</h3><p><a href="https://github.com/wspr-ncsu/sms-phishing">Nahapetyan et al. (2024)</a> released gateway phishing messages. After filtering and deduplication, 1,113 from 2022 supplement training. Among 425 per 2023 snapshot, ${D.sets.test_2023.rule.n} texts match exactly across runs. Every matched text contains a domain or URL.</p>
    <h3>Synthetic stress test</h3><p>109 simulated scams and 110 legitimate examples represent contemporary writing styles. A separate 120 legitimate examples supplement training. The simulation cannot estimate the frequency or cost of real scams.</p></section>
    <section class="card prose">${title("pulse","Classifiers & checks")}
    <h3>Three learned models</h3><p>TF-IDF logistic regression uses single words and word pairs. A bidirectional LSTM learns word embeddings and pools the strongest hidden activations. <a href="https://arxiv.org/abs/1910.01108">DistilBERT</a> starts with pretrained language representations. Both neural models select the epoch with the best historical validation F1.</p>
    <h3>Reading an explanation</h3><p>The analyzer removes each whitespace-separated word and compares log-odds. Red means removal lowered the score. Teal means removal raised it. Interactions and truncation can change these effects. The BiLSTM keeps 60 tokens and the transformer keeps 64 including special tokens.</p>
    <h3>Why test links?</h3><p><a href="https://arxiv.org/abs/2004.07780">Shortcut learning</a> and <a href="https://aclanthology.org/2020.acl-main.442/">CheckList</a> motivate testing sensitivity to individual cues. A URL rule offers a transparent baseline. The paired test deletes the matched span, which can also change grammar.</p></section></div>
    <section class="card gap prose">${title("info","Scope & responsible use")}<p>This is an educational prototype. It cannot authenticate senders, inspect sites or protect a phone automatically. Do not paste real credentials or identifying details. Example domains are inert text. ${hosted?privacy+" The hosted service returns live model scores for custom texts.":"Offline custom scoring uses the simple link rule."} Run <code>uv run python app.py --open</code> with local weights to compare new messages across trained models.</p></section>`;
}
function render(){
  cancelPending();
  request++;
  const key=Object.hasOwn(tabs,location.hash.slice(1))?location.hash.slice(1):"analyzer";
  $("nav").innerHTML=Object.entries(tabs).map(([k,v])=>`<a href="#${k}" ${k===key?'aria-current="page" class="on"':""}>${icon(k,17)}${v}</a>`).join("");
  ({analyzer,results,shift,lab,methods})[key]();
  window.scrollTo(0,0);
}
window.addEventListener("hashchange",render);
showMode();render();
// Wake the free server as soon as the page opens. No message text is sent.
if(hosted)fetch(hosted+"/api/status",{cache:"no-store",credentials:"omit",referrerPolicy:"no-referrer"}).catch(()=>{});
if(["localhost","127.0.0.1"].includes(location.hostname)){
  fetch("/api/status").then(r=>r.json()).then(data=>{local=data;showMode()}).catch(()=>{});
}
