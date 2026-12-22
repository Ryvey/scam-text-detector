// No browser or npm dependencies. Exercise the public viewer and render functions.
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert/strict");
const html = fs.readFileSync("ScamScope.html","utf8");
const elements = new Map();
function element(id){
  if (!elements.has(id)) elements.set(id, {
    id, children:[], dataset:{}, value:"", innerHTML:"", scrollIntoView(){}, focus(){}
  });
  return elements.get(id);
}
element("data").textContent=html.split('type="application/json">')[1].split("</script>")[0];
const app=vm.createContext({
  document:{getElementById:element},location:{hostname:"",hash:""},
  window:{scrollTo(){},addEventListener(){}}
});
const run=src=>vm.runInContext(src,app);
run(html.split("<script>")[1].split("</script>")[0]);
assert.match(element("result").innerHTML,/Likely scam/);
element("edit").onclick();
assert.match(element("detail").innerHTML,/Restore link/);
assert.match(element("result").innerHTML,/Models disagree/);
for(const section of ["results","shift","lab","methods","analyzer"]){
  run("location.hash='#"+section+"';render()");
  assert.ok(element("page").innerHTML.length>500);
}
run("currentText=D.records[100].text;run()");
assert.match(element("result").innerHTML,/missed this simulated scam/);
run("currentText='<b>test</b>';run()");
assert.doesNotMatch(element("detail").innerHTML,/<b>test/);
assert.match(element("result").innerHTML,/Offline link rule/);
run("currentText=linkedCase.text;run()");
assert.match(element("result").innerHTML,/This is a false alarm/);
assert.match(element("result").innerHTML,/Saved · Legitimate/);
run("location.hash='#lab';render()");
assert.match(element("page").innerHTML,/35 \/ 40/);
assert.equal(run("D.records.length"),219);
assert.equal(run("Object.hasOwn(D,'portable')"),false);
assert.equal(run("D.presets.length"),5);
console.log("Five views, removal, missed scam, and offline rule passed.");
