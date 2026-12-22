// Browser logic without network access. Check consent, training selection, errors and stale responses.
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const html = fs.readFileSync(process.argv[2] || "ScamScope.html","utf8");
const elements = new Map();
function element(id){
  if(!elements.has(id)) elements.set(id, {
    id, children:[], dataset:{}, value:"", innerHTML:"", scrollIntoView(){}, focus(){}
  });
  return elements.get(id);
}
element("data").textContent=html.split('type="application/json">')[1].split("</script>")[0];
const origin = html.match(/name="scamscope-api" content="([^"]+)"/)?.[1] || "https://test.onrender.com";
const calls=[];
const names=["baseline","lstm","bert"];
let failure=0;
const network=async (url,options)=>{
  calls.push({url,options});
  assert.equal(options.credentials,"omit");
  if(url===origin+"/api/status")return {ok:true,json:async()=>({"":names,"_updated_synth":names})};
  assert.equal(url,origin+"/api/analyze");
  assert.equal(options.method,"POST");
  const body=JSON.parse(options.body);
  const row={text:body.text,models:{baseline:{score:.2},lstm:{score:.4},bert:{score:.6}}};
  if(failure===1)return {ok:false,status:429};
  if(failure===2)delete row.models.bert;
  return {ok:true,json:async()=>[row]};
};
const app=vm.createContext({
  document:{getElementById:element,querySelector:()=>({content:origin})},
  location:{hostname:"ryvey.github.io",origin:"https://ryvey.github.io",hash:""},
  fetch:network,AbortController,setTimeout,clearTimeout,
  window:{scrollTo(){},addEventListener(){}}
});
const run=src=>vm.runInContext(src,app);
run(html.split("<script>")[1].split("</script>")[0]);
(async()=>{
  // Opening the page only wakes the server. It must not send any text.
  assert.equal(calls.length,1);
  assert.equal(calls[0].url,origin+"/api/status");
  assert.equal(calls[0].options.body,undefined);
  calls.length=0;
  assert.match(element("result").innerHTML,/Saved/);
  assert.match(element("page").innerHTML,/sends your text/);
  element("message").value="Meet <b>me</b> tomorrow";
  element("message").oninput();
  run("render()");
  assert.equal(calls.length,0);
  await element("run").onclick();
  assert.equal(calls.length,2);
  assert.equal(JSON.parse(calls[1].options.body).suffix,"_updated_synth");
  assert.match(element("result").innerHTML,/Live inference/);
  assert.doesNotMatch(element("detail").innerHTML,/<b>me/);
  run('suffix="";analyzer()');
  assert.equal(calls.length,2);
  await element("run").onclick();
  assert.equal(JSON.parse(calls[2].options.body).suffix,"");
  for(failure of [1,2]){
    await element("run").onclick();
    assert.match(element("result").innerHTML,/No prediction/);
    assert.doesNotMatch(element("result").innerHTML,/Live inference|Offline link rule/);
    assert.equal(element("run").disabled,false);
  }
  failure=0;
  const pending=element("run").onclick();
  element("clear").onclick();
  await pending;
  assert.equal(element("message").value,"");
  assert.doesNotMatch(element("result").innerHTML,/Live inference/);
  console.log("Hosted viewer passed: drafts, status, both setups, escaping, failed or incomplete responses, cancellation.");
})().catch(e=>{console.error(e);process.exitCode=1});
