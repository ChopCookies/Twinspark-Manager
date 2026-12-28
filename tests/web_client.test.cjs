/* Run with node --test tests/web_client.test.cjs. No browser dependencies. */
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

test("monitoring distinguishes unavailable readings and stale data from zero", () => {
  const c = client();
  const missing = c.run("systemNode('A', {}, [], 10)");
  assert.match(missing, /waiting for agent/);
  assert.match(missing, /Unavailable on this device/);
  assert.doesNotMatch(missing, /0 GiB|0<small>%/);
  const zero = c.run("systemNode('A', {cpu_pct:0, gpu:{power_w:0}, stale:true, error:'<offline>'}, [], 10)");
  assert.match(zero, /stale \/ disconnected/);
  assert.match(zero, /0<small>%/);
  assert.match(zero, /&lt;offline&gt;/);
});

test("maintenance failure offers recovery and escapes node errors", () => {
  const c = client();
  const result = c.run("maintenanceProgress({state:'failed', phase:'update', order:['B','A'], index:0, error:'<unsafe text>'})");
  assert.match(result, /Recheck progress/);
  assert.match(result, /Release after repair/);
  assert.match(result, /&lt;unsafe text&gt;/);
});

test("a hand-typed percent sign in the address bar cannot break routing", () => {
  const c = client();
  assert.equal(c.run("safeDecode('%E0%A4%A')"), "%E0%A4%A");
  assert.equal(c.run("safeDecode('my%20profile')"), "my profile");
});

function client() {
  const elements = new Map(), events = new Map(), storage = new Map();
  const element = id => {
    if (!elements.has(id)) elements.set(id, { value: "", textContent: "", innerHTML: "", disabled: false });
    return elements.get(id);
  };
  const context = vm.createContext({
    console, URLSearchParams, TextDecoder, setTimeout, clearInterval, setInterval,
    sessionStorage: { getItem: k => storage.get(k), setItem: (k, v) => storage.set(k, v), removeItem: k => storage.delete(k) },
    window: { addEventListener: (name, fn) => events.set(name, fn) },
    document: { addEventListener() {}, querySelector: element },
  });
  for (const file of ["app.js", "start.js", "remote.js", "bench.js", "keys.js", "playground.js", "client.js"]) {
    vm.runInContext(fs.readFileSync(path.join(__dirname, "../twinspark/web/src/js", file), "utf8"), context, { filename: file });
  }
  return { context, element, events, storage, run: code => vm.runInContext(code, context) };
}

test("keyless sessions navigate; locked sessions ignore navigation", () => {
  const c = client();
  c.run("var navigations = 0; route = () => navigations++; S.unlocked = true;");
  c.events.get("hashchange")();
  assert.equal(c.run("navigations"), 1);
  c.run("S.unlocked = false");
  c.events.get("hashchange")();
  assert.equal(c.run("navigations"), 1);
});

test("loading a recipe file clears the URL and preserves its contents for review", async () => {
  const c = client();
  c.context.recipeBytes = new TextEncoder().encode('name: example\ncommand: vllm serve org/model');
  c.run("toast = () => {}; document.querySelector('#paste-url').value = 'https://old/recipe';");
  await c.run("loadRecipeFile({name:'recipe.yaml', size:recipeBytes.byteLength, arrayBuffer:async()=>recipeBytes.buffer})");
  assert.equal(c.element("#paste-url").value, "");
  assert.match(c.element("#paste-text").value, /vllm serve org\/model/);
  await assert.rejects(c.run("loadRecipeFile({size:512*1024+1})"), /too large/);
});

test("late recipe file reads cannot change a different view", async () => {
  const c = client();
  c.context.recipeBytes = new TextEncoder().encode("new recipe");
  await c.run("loadRecipeFile({size:10, arrayBuffer:async()=>{S.gen++; return recipeBytes.buffer;}})");
  assert.equal(c.element("#paste-text").value, "");
});

test("split composition validates distinct names before creating a snapshot", async () => {
  const c = client();
  c.run(`
    var calls = [], destination;
    api = async (method, path, body) => { calls.push({path,body}); return {name:body.name}; };
    formBox = async (title, fields, options) => {
      const values = {name:'duo',node_a:'chat',node_b:'coder',alias_a:'default',alias_b:'default'};
      try { await options.validate(values); } catch (e) { if (!e.message.includes('different')) throw e; }
      if (calls.length) throw new Error('created before validation');
      values.alias_b = 'code'; await options.validate(values); return values;
    };
    go = hash => { destination = hash; };
  `);
  await c.run("splitFlow([{name:'chat',model:'org/chat',topology:'single-a'},{name:'coder',model:'org/code',topology:'single-b'}])");
  const calls = JSON.parse(c.run("JSON.stringify(calls)"));
  assert.equal(calls.length, 1);
  assert.equal(calls[0].path, "/api/v1/profiles/compose/split");
  assert.equal(calls[0].body.alias_b, "code");
  assert.equal(c.run("destination"), "#/profiles/duo");
});

test("preparation progress shows the simulation limit and exact-revision switch", () => {
  const c = client();
  const html = c.run("jobHtml({job_id:'prepare-1', kind:'prepare', state:'completed', steps:[], payload:{profile:'duo', revision:'r2',dry_run:true}})");
  assert.match(html, /Preparation complete/);
  assert.match(html, /real hardware still needs testing/);
  assert.match(html, /Switch to prepared revision/);
  assert.doesNotMatch(html, /<b>Serving\./);
});

test("connection errors keep the login gate closed without saving the key", async () => {
  const c = client();
  c.run("api = async () => { throw new ApiError('controller not reachable', 0); }; var booted = false; boot = () => { booted = true; };");
  await c.run("unlock('candidate-key')");
  assert.equal(c.run("booted"), false);
  assert.equal(c.run("S.key"), "");
  assert.equal(c.storage.has("tsm_key"), false);
  assert.equal(c.element("#gate-err").textContent, "controller not reachable");
});

test("recipe import saves the reviewed snapshot without fetching the URL again", async () => {
  const c = client();
  c.run(`
    var calls = [], destination;
    api = async (method, path, body) => {
      calls.push({ method, path, body });
      if (path.endsWith('import-recipe')) return { draft: { name: 'original', simple: { model: 'org/reviewed', topology: 'tp2' }, advanced: { mods: [] }, source: { ref: body.url } }, report: {} };
      return { name: body.name };
    };
    modal = async options => {
      const input = { value: 'renamed', reportValidity: () => true };
      await options.actions[1].validate({ querySelector: () => input });
      return { value: 'go' };
    };
    toast = () => {}; go = hash => { destination = hash; };
  `);
  await c.run("previewImport({url:'https://example.com/recipe.yaml'})");
  const calls = JSON.parse(c.run("JSON.stringify(calls)"));
  assert.deepEqual(calls.map(c => c.path), ["/api/v1/cookbook/import-recipe", "/api/v1/profiles"]);
  assert.equal(calls[0].body.preview, true);
  assert.equal(calls[1].body.name, "renamed");
  assert.equal(calls[1].body.simple.model, "org/reviewed");
  assert.equal(calls[1].body.source.ref, "https://example.com/recipe.yaml");
  assert.equal(c.run("destination"), "#/profiles/renamed");
});

test("automatic import prepares the reviewed snapshot with a stable request ID", async () => {
  const c = client();
  c.run(`
    var calls = [], destination;
    api = async (method, path, body) => {
      calls.push({path,body});
      if (path.endsWith('import-recipe')) return {draft:{name:'recipe',simple:{model:'org/reviewed'},advanced:{mods:[]}},report:{}};
      return {job_id:'integration-1'};
    };
    modal = async options => {
      const root = {querySelector:()=>({value:'my-recipe',reportValidity:()=>true})};
      // Repeating after an uncertain response must not start a second job.
      await options.actions[2].validate(root); await options.actions[2].validate(root);
      return {value:'prepared'};
    };
    toast = () => {}; go = hash => { destination = hash; };
  `);
  await c.run("previewImport({url:'https://example.com/recipe.yaml'})");
  const calls = JSON.parse(c.run("JSON.stringify(calls)"));
  assert.deepEqual(calls.map(x => x.path), ['/api/v1/cookbook/import-recipe','/api/v1/cookbook/integrate','/api/v1/cookbook/integrate']);
  assert.equal(calls[1].body.request_id, calls[2].body.request_id);
  assert.equal(calls[1].body.draft.simple.model, 'org/reviewed');
  assert.equal(calls[1].body.draft.name, 'my-recipe');
  assert.equal(c.run('destination'), '#/jobs/integration-1');
});

test("integration progress exposes cancellation, retry and exact prepared pins", () => {
  const c = client();
  const running = c.run("jobHtml({job_id:'i1',kind:'integration',state:'running',steps:[],payload:{profile:'duo'}})");
  assert.match(running, /pinning/);
  assert.match(running, /data-act="cancel"/);
  assert.doesNotMatch(running, /prepared-activate/);
  const failed = c.run("jobHtml({job_id:'i1',kind:'integration',state:'failed',steps:[],error:'<offline>',payload:{profile:'duo'}})");
  assert.match(failed, /Retry preparation/);
  assert.match(failed, /&lt;offline&gt;/);
  assert.doesNotMatch(failed, /Switch to prepared revision/);
  const ready = c.run("jobHtml({job_id:'i1',kind:'integration',state:'completed',steps:[],payload:{profile:'duo',dry_run:true,resolved:{model:'org/a@123',image:'image@sha256:123',secondary:{model:'org/b@456',image:'image@sha256:456'}}}})");
  assert.match(ready, /real hardware still needs testing/);
  assert.match(ready, /Switch to prepared revision/);
  assert.match(ready, /Node A/); assert.match(ready, /Node B/);
});

test("automatic preparation ignores profile responses arriving after navigation", async () => {
  const c = client();
  c.run(`
    var calls = [], destination;
    busy = (btn, fn) => fn(); toast = () => {}; go = hash => { destination = hash; };
    api = async (method, path) => { calls.push(path); S.gen++; return {draft:{name:'duo'}}; };
  `);
  await c.run("automateRecipe('duo', null)");
  assert.equal(c.run("calls.length"), 1);
  assert.equal(c.run("destination"), undefined);
});

test("recipe update review shows retained conflicts and escapes source changes", () => {
  const c = client();
  const html = c.run("recipeUpdateHtml({profile:'chat',previous_sha256:'a'.repeat(64),sha256:'b'.repeat(64),preserved:['simple.context_length'],conflicts:['simple.context_length'],changes:[{field:'image_hint',before:'old',after:'<new>'}]})");
  assert.match(html, /separate profile/);
  assert.match(html, /Both you and upstream changed/);
  assert.match(html, /Your values are retained/);
  assert.match(html, /&lt;new&gt;/);
  assert.doesNotMatch(html, /<new>/);
});

test("source update preparation uses its merged snapshot without a second fetch", async () => {
  const c = client();
  c.run(`
    var calls = [], destination;
    busy = (btn, fn) => fn(); toast = () => {}; go = hash => { destination = hash; };
    api = async (method,path,body) => {
      calls.push({path,body});
      if (path.includes('/updates')) return {updates:[{profile:'chat',status:'changed',previous_sha256:'aaa',sha256:'bbb',preserved:[],conflicts:[],changes:[],preview:{draft:{name:'chat-update',simple:{model:'org/new'},advanced:{mods:[]}},report:{}}}]};
      return {job_id:'updated-job'};
    };
    modal = async options => {
      await options.actions[2].validate({querySelector:()=>({value:'chat-update',reportValidity:()=>true})});
      return {value:'prepared'};
    };
  `);
  await c.run("checkRecipeUpdate('chat', null)");
  const calls = JSON.parse(c.run('JSON.stringify(calls)'));
  assert.deepEqual(calls.map(x => x.path), ['/api/v1/cookbook/updates?profile=chat','/api/v1/cookbook/integrate']);
  assert.equal(calls[1].body.draft.simple.model, 'org/new');
  assert.equal(c.run('destination'), '#/jobs/updated-job');
});

test("late recipe previews cannot open over a different view", async () => {
  const c = client();
  c.run("api = async () => { S.gen++; return {}; }; var opened = false; importDraft = () => { opened = true; };");
  await c.run("previewImport({text:'command: vllm serve org/model'})");
  assert.equal(c.run("opened"), false);
});

test("search combines words with the selected filter and clear restores all rows", () => {
  const c = client();
  c.run(`
    libraryToolbar('test', '', [['all', 'All'], ['tp2', 'TP2']]);
    document.querySelector('#test-filter').value = 'all';
    bindLibrary('test', [
      { name: 'glm-fast', model: 'org/glm', quantization: 'nvfp4', topology: 'tp2' },
      { name: 'glm-small', model: 'org/glm', quantization: 'bf16', topology: 'single-a' },
      { name: 'qwen', model: 'org/qwen', quantization: 'nvfp4', topology: 'tp2' }
    ], row => row.name, (row, filter) => filter === 'all' || row.topology === filter, 'empty');
  `);
  const search = c.element("#test-search"), filter = c.element("#test-filter");
  search.value = "GLM nvfp4"; search.oninput();
  assert.equal(c.element("#test-count").textContent, "1 of 3 shown");
  assert.equal(c.element("#test-items").innerHTML, "glm-fast");
  search.value = ""; search.oninput(); filter.value = "tp2"; filter.onchange();
  assert.equal(c.element("#test-count").textContent, "2 of 3 shown");
  search.focus = () => {};
  c.element("#test-clear").onclick();
  assert.equal(c.element("#test-count").textContent, "3 of 3 shown");
  assert.equal(c.element("#test-clear").disabled, true);
});

test("invalid or duplicate overrides are not silently ignored", () => {
  const c = client();
  c.element("#paste-text").value = "command: vllm serve org/model";
  for (const input of ["ctx 8192", "ctx=8192\nctx=16384", "=8192"]) {
    c.element("#paste-over").value = input;
    assert.throws(() => c.run("pasteBody()"), /Override line/);
  }
  c.element("#paste-over").value = "ctx=8192\nutil=0.85\nmode=auto";
  assert.deepEqual(JSON.parse(c.run("JSON.stringify(pasteBody().overrides)")), { ctx: 8192, util: 0.85, mode: "auto" });
});

test("pasting text alongside a URL requires choosing the intended source", () => {
  const c = client();
  c.element("#paste-text").value = "command: vllm serve org/model";
  c.element("#paste-url").value = "https://example.com/recipe.yaml";
  assert.throws(() => c.run("pasteBody()"), /either a recipe URL or pasted text/);
});

test("get-started checklist highlights the next step, escapes node errors and shows commands", () => {
  const c = client();
  const html = c.run(`startHtml(${JSON.stringify({
    done: 1, total: 3, complete: false, next: "link", dry_run: true,
    steps: [
      { id: "nodes", title: "Both Sparks are connected", status: "done", detail: "A and B reachable", required: true, fix: null },
      { id: "link", title: "QSFP link", status: "todo", detail: "<img src=x onerror=alert(1)>", required: true,
        fix: { command: "sudo tsm rdma --apply", href: "#/diagnostics/link", label: "Run a link test" } },
      { id: "live", title: "Real containers", status: "todo", detail: "dry-run on A", required: false, fix: null },
      { id: "recipe", title: "Import a recipe", status: "todo", detail: "later", required: true, fix: null },
    ],
  })})`);
  assert.match(html, /1 of 3 required steps done/);
  assert.match(html, /Dry-run mode/);
  assert.match(html, /sudo tsm rdma --apply/);
  assert.doesNotMatch(html, /<img src=x/);
  assert.match(html, /&lt;img src=x/);
  assert.equal((html.match(/class="card start-step [a-z]+ accent"/g) || []).length, 1);   // exactly one highlighted step
  assert.match(html, />suggested</);                                                        // optional todo is not "next"
  assert.match(html, />later</);
  const demo = c.run(`startHtml(${JSON.stringify({ done: 0, total: 1, complete: false, next: null, dry_run: true, demo: true, steps: [] })})`);
  assert.match(demo, /tsm demo/);
  assert.doesNotMatch(demo, /Dry-run mode/);
});

test("navigation lists Get started first and routes to it", () => {
  const c = client();
  assert.equal(c.run("NAV[0][0]"), "start");
  assert.ok(c.run("ROUTES[0][0].test('/start')"));
});

// ---- Remote page -------------------------------------------------------------------------------
const NODE_B = {
  node: "B", reachable: true, hostname: "spark-b", uptime_s: 93784, kernel: "6.11.0-nvidia", version: "0.4.1",
  privd: true, terminal_service: true, wake_configured: true, plug_configured: true, mac: "aa:bb:cc:dd:ee:ff",
  plug_actions: ["off", "on"], power_pending: [],
  policy: { terminal: true, reboot: false, poweroff: false, boot_next: false, wol: false, error: null },
  interfaces: [{ name: "enP7s7", mac: "aa:bb:cc:00:00:01", wol: "d", wol_supported: "pumbg" }],
};
const OV = { controller_node: "A", active: "qwen3", nodes: { A: { ...NODE_B, node: "A" }, B: NODE_B } };

test("remote page lists the switches and tells the operator the exact command to turn one on", () => {
  const c = client();
  const html = c.run(`remoteStatusHtml(${JSON.stringify(NODE_B)}, ${JSON.stringify(OV)})`);
  assert.match(html, /Node B/);
  assert.match(html, /online/);
  assert.match(html, /sudo tsm remote enable reboot/);
  assert.match(html, /sudo tsm remote enable boot-next/);
  assert.doesNotMatch(html, /sudo tsm remote enable terminal/, "the terminal is already on");
  assert.match(c.run(`remoteStatusHtml(${JSON.stringify({ ...NODE_B, node: "A" })}, ${JSON.stringify(OV)})`), /runs the controller/);
});

test("remote page escapes everything that comes from a node", () => {
  const c = client();
  const evil = { ...NODE_B, hostname: "<img src=x onerror=alert(1)>", kernel: "<b>k</b>", policy: { ...NODE_B.policy, error: "<script>x</script>" } };
  const html = c.run(`remoteStatusHtml(${JSON.stringify(evil)}, ${JSON.stringify(OV)})`);
  assert.doesNotMatch(html, /<img src=x|<script>|<b>k<\/b>/);
  assert.match(html, /&lt;img src=x onerror=alert\(1\)&gt;/);
  const down = c.run(`remoteStatusHtml(${JSON.stringify({ node: "B", reachable: false, error: "<svg onload=1>", policy: {} })}, ${JSON.stringify(OV)})`);
  assert.match(down, /not reachable/);
  assert.doesNotMatch(down, /<svg onload/);
  const reach = c.run(`remoteReachHtml(${JSON.stringify({ verdict: "host_down", summary: "<i>x</i>", steps: ["<u>y</u>"], agent_port_open: false, ssh_port_open: false, terminal_port_open: false })})`);
  assert.doesNotMatch(reach, /<i>x|<u>y/);
});

test("remote power buttons stay disabled until the node allows them, and say why", () => {
  const c = client();
  const off = c.run(`remotePowerHtml(${JSON.stringify(NODE_B)}, ${JSON.stringify(OV)})`);
  assert.match(off, /data-act="reboot" disabled/);
  assert.match(off, /data-act="poweroff" disabled/);
  assert.match(off, /sudo tsm remote enable poweroff/);
  const on = { ...NODE_B, policy: { ...NODE_B.policy, reboot: true, poweroff: true, boot_next: true, wol: true } };
  const html = c.run(`remotePowerHtml(${JSON.stringify(on)}, ${JSON.stringify(OV)})`);
  assert.doesNotMatch(html, /data-act="reboot" disabled/);
  assert.match(html, /data-act="plug-cycle"/);
  const noHelper = c.run(`remotePowerHtml(${JSON.stringify({ ...on, privd: false })}, ${JSON.stringify(OV)})`);
  assert.match(noHelper, /data-act="reboot" disabled/, "no privileged helper, no power buttons");
});

test("a node that runs the controller cannot be woken by itself, and a missing plug is explained", () => {
  const c = client();
  const a = c.run(`remotePowerHtml(${JSON.stringify({ ...NODE_B, node: "A", plug_configured: false })}, ${JSON.stringify(OV)})`);
  assert.match(a, /this node runs the controller/);
  assert.doesNotMatch(a, /data-act="wake"/);
  assert.match(a, /nodes\.A\.plug/);
});

test("terminal card explains why it is unavailable and offers touch keys", () => {
  const c = client();
  const off = c.run(`remoteTerminalHtml(${JSON.stringify({ ...NODE_B, policy: { ...NODE_B.policy, terminal: false } })})`);
  assert.match(off, /sudo tsm remote enable terminal/);
  assert.match(off, /data-act="term-open" disabled/);
  const nosvc = c.run(`remoteTerminalHtml(${JSON.stringify({ ...NODE_B, terminal_service: false })})`);
  assert.match(nosvc, /sudo tsm remote enable terminal/);
  const on = c.run(`remoteTerminalHtml(${JSON.stringify(NODE_B)})`);
  assert.doesNotMatch(on, /data-act="term-open" disabled/);
  for (const k of ["Esc", "Tab", "Ctrl-C", "Ctrl-D"]) assert.match(on, new RegExp(`data-key="${k}"`));
  assert.equal(c.run("TERM_KEYS['Ctrl-C']"), "\x03");
});

test("remote tab and route are registered, and look-alike paths do not match", () => {
  const c = client();
  assert.equal(c.run("NAV.some(n => n[0] === 'remote')"), true);
  assert.equal(c.run("ROUTES.some(([re]) => re.test('/remote/B') && re.test('/remote'))"), true);
  assert.equal(c.run("ROUTES.some(([re]) => re.test('/remote/B/../x'))"), false);
});

test("link results say simulated, show failures as unavailable and escape errors", () => {
  const c = client();
  const sim = c.run(`linkResultHtml(${JSON.stringify({ mode: "tcp", simulated: true, streams: 4, duration_s: 5, initiator: { bandwidth_gbps: 41.7, dry_run: true } })})`);
  assert.match(sim, /Simulated\./);
  assert.match(sim, /4 TCP stream\(s\)/);
  const failed = c.run(`linkResultHtml(${JSON.stringify({ mode: "rdma", simulated: false, duration_s: 5, hcas: { A: ["rocep1s0f1", "roceP2p1s0f1"] },
    errors: ["ib_write_bw on roceP2p1s0f1 exited with code 1: <bad>"],
    initiator: { bandwidth_gbps: null, measured_gbps: 111.6, per_hca: [{ hca: "rocep1s0f1", gbps: 111.6 }, { hca: "roceP2p1s0f1", gbps: null }] } })})`);
  assert.doesNotMatch(failed, /Simulated/);
  assert.match(failed, /<div class="k">Bandwidth<\/div><div class="v">unavailable/);
  assert.match(failed, /<div class="k">roceP2p1s0f1<\/div><div class="v">unavailable/);
  assert.doesNotMatch(failed, /<bad>/);
  assert.match(failed, /&lt;bad&gt;/);
  assert.match(c.run(`linkResultHtml({initiator:{error:"connection refused <x>"}})`), /Link test failed\..*&lt;x&gt;/);
});

test("startup evidence shows both ranks, the first error and a download per log", () => {
  const c = client();
  const html = c.run(`evidenceHtml(${JSON.stringify({ profile: "glm", revision_id: "r1", images: ["img@sha256:1"], limits: { max_log_chars: 2000000, kept_jobs: 20 },
    containers: [
      { node: "A", name: "tsm-glm-a", status: "exited", exit_code: 1, memory: { mem_available_gib: 3.2, mem_total_gib: 121.6, page_cache_gib: 1, swap_used_gib: 0 },
        kernel_gpu_mem_errors: 129, first_error: "torch.OutOfMemoryError: <oom>", final_error: "RuntimeError: Engine core initialization failed", file: "A-tsm-glm-a.log", bytes: 4096 },
      { node: "B", name: "tsm-glm-b", error: "agent unreachable" }] })})`);
  assert.match(html, /Node A · <span class="mono">tsm-glm-a/);
  assert.match(html, /exited, exit code 1/);
  assert.match(html, /129 out-of-memory message/);
  assert.match(html, /data-act="evidence-log" data-file="A-tsm-glm-a.log"/);
  assert.match(html, /&lt;oom&gt;/);
  assert.match(html, /no evidence: agent unreachable/);
  assert.match(html, /exit code 1 does not rule out a GPU memory failure/);
  assert.equal(c.run("evidenceHtml(null)"), "");
});

test("work items name image, weights, drafter, copy and verify separately", () => {
  const c = client();
  const html = c.run(`phasesHtml(${JSON.stringify([
    { key: "image:x:A", kind: "image", label: "image ghcr.io/x@sha256:1 on node A", state: "reused", detail: "already on the node" },
    { key: "drafter:d@b:A", kind: "drafter", label: "drafter incoai/d@bbbb on node A", state: "running", detail: "downloading", progress: 0.4, ref: "incoai/d@" + "b".repeat(40) },
    { key: "copy:d@b:A>B", kind: "copy", label: "copy drafter node A → node B over QSFP", state: "failed", detail: "<rsync>" }])})`);
  assert.match(html, /data-key="phase:image:x:A"/);
  assert.match(html, />reused</);
  assert.match(html, /width:40%/);
  assert.match(html, /&lt;rsync&gt;/);
  assert.equal(c.run("phasesHtml([])"), "");
});

test("cache cells keep complete, external and verified apart", () => {
  const c = client();
  assert.match(c.run(`cacheCell({complete:true, managed:false, verified:false})`), /external cache — reused as is, no new download/);
  assert.match(c.run(`cacheCell({complete:true, managed:true, verified:true})`), /checksum verified/);
  assert.match(c.run(`cacheCell({complete:true, managed:true, verified:false})`), /checksums not verified/);
  assert.match(c.run(`cacheCell({complete:false})`), /partial/);
});

test("a recipe without an image asks for one; one with a hint or pin does not", () => {
  const c = client();
  assert.equal(c.run(`needsImage({image_hint:null, identity:null})`), true);
  assert.equal(c.run(`needsImage({image_hint:"ghcr.io/x:y", identity:null})`), false);
  assert.equal(c.run(`needsImage({image_hint:null, identity:{image:"x"}})`), false);
  const html = c.run(`imageFieldsHtml({image_hint:null, identity:null, source:{url:"https://github.com/getrefined/x"}, secondary:{image_hint:null, identity:null}})`);
  assert.match(html, /names no vLLM image/);
  assert.match(html, /id="imp-image-a"/);
  assert.match(html, /id="imp-image-b"/);
  assert.match(html, /github.com\/getrefined\/x/);
  assert.equal(c.run(`imageFieldsHtml({image_hint:"x"})`), "");
});

test("remote access summary matches the CLI wording", () => {
  const c = client();
  const s = c.run(`accessSummary({ssh:{running:true, starts_at_boot:false}, tailscale:{installed:true, running:true, ip:"100.64.0.7", serve:{manager_forwarded:false}}, default_target:"multi-user.target"})`);
  assert.equal(s, "SSH running, NOT enabled at boot; Tailscale up 100.64.0.7 · manager NOT forwarded (tsm remote tailscale-serve); boots into multi-user.target");
});

test("live views carry their key and keyed rows", () => {
  const c = client();
  const job = c.run(`jobHtml(${JSON.stringify({ job_id: "act-0123456789", kind: "activation", state: "running", created_at: 0, steps: [{ stage: "validating", status: "ok" }], payload: { profile: "glm" } })})`);
  assert.match(job, /data-live="job:act-0123456789"/);
  assert.match(job, /data-key="stage:validating"/);
  assert.match(job, /data-key="stage:loading"/);
});

test("recipe links are http(s) only and the boot setting of tailscaled is shown", () => {
  const c = client();
  assert.equal(c.run(`webUrl("javascript:alert(1)")`), "");
  assert.equal(c.run(`webUrl(" data:text/html,x")`), "");
  assert.equal(c.run(`webUrl("https://github.com/x/y")`), "https://github.com/x/y");
  const html = c.run(`imageFieldsHtml({name:"q", source:{url:"javascript:alert(1)"}})`);
  assert.match(html, /names no vLLM image/);
  assert.doesNotMatch(html, /javascript:/);
  assert.match(c.run(`imageFieldsHtml({name:"q", source:{url:"https://example.org/r"}})`), /href="https:\/\/example\.org\/r"/);
  const s = c.run(`accessSummary({ssh:{}, tailscale:{installed:true, running:true, ip:"100.64.0.7", service:{enabled:"disabled"}}})`);
  assert.match(s, /Tailscale up 100\.64\.0\.7, NOT enabled at boot/);
});

test("a failed start being cleaned up has no Cancel, and an excerpt stays when no rank had an error", () => {
  const c = client();
  const base = { job_id: "act-0123456789", kind: "activation", created_at: 0, payload: { profile: "glm" } };
  const cleaning = c.run(`jobHtml(${JSON.stringify({ ...base, state: "running", error: "loading: boom",
    rollback: "saving the startup logs of every rank, then stopping the partial containers",
    steps: [{ stage: "loading", status: "failed", log_excerpt: "tail of the log" }] })})`);
  assert.doesNotMatch(cleaning, /data-act="cancel"/);
  assert.match(cleaning, /saving the startup logs of every rank/);
  const running = c.run(`jobHtml(${JSON.stringify({ ...base, state: "running", steps: [{ stage: "loading", status: "running" }] })})`);
  assert.match(running, /data-act="cancel"/);
  const unreachable = c.run(`jobHtml(${JSON.stringify({ ...base, state: "failed", error: "loading: boom",
    steps: [{ stage: "loading", status: "failed", log_excerpt: "tail of the log" }],
    payload: { profile: "glm", startup_evidence: { containers: [{ node: "B", name: "tsm-b", error: "agent unreachable" }] } } })})`);
  assert.match(unreachable, /Log excerpt/);
  const shown = c.run(`jobHtml(${JSON.stringify({ ...base, state: "failed", error: "loading: boom",
    steps: [{ stage: "loading", status: "failed", log_excerpt: "tail of the log" }],
    payload: { profile: "glm", startup_evidence: { containers: [{ node: "B", name: "tsm-b", first_error: "OOM" }] } } })})`);
  assert.doesNotMatch(shown, /Log excerpt/);
  assert.match(shown, /Startup evidence/);
});

test("first-night easter egg: the Konami code on the dashboard, never while typing", () => {
  const c = client();
  c.context.location = { hash: "#/dashboard" };
  c.run("var shown = []; toast = (m, k) => shown.push([m, k]);");
  const keys = ["ArrowUp", "ArrowUp", "ArrowUp", "ArrowDown", "ArrowDown", "ArrowLeft", "ArrowRight", "ArrowLeft", "ArrowRight", "B", "a"];
  const press = (target) => keys.forEach(key => c.context.firstNight({ key, target }));
  press({ tagName: "INPUT" });
  assert.equal(c.run("shown.length"), 0);
  press({ tagName: "BODY" });
  assert.equal(c.run("shown.length"), 1);
  assert.match(c.run("shown[0][0]"), /^The two Sparks spent their first night together\.\nNothing happened: node B was still in dry-run\./);
  assert.equal(c.run("shown[0][1]"), "egg");
  c.context.location = { hash: "#/jobs" };
  press({ tagName: "BODY" });
  assert.equal(c.run("shown.length"), 1);
});

/* 0.6 memory plan and startup timeline */
function planFixture() {
  const bucket = (key, label, gib, source, phase, note = "", low = gib, high = gib) => ({ key, label, gib, low, high, source, phase, note });
  const node = (startupOk) => ({
    mem_total_gib: 121.6, mem_total_source: "measured", gpu_memory_utilization: 0.85, vllm_claim_gib: 103.36,
    buckets: [bucket("os_kernel_docker", "OS, kernel + Docker", 8.6, "measured", "resident", "MemTotal - MemAvailable"),
      bucket("desktop", "Desktop session", null, "unknown", "resident", "not read yet", null, null),
      bucket("other_apps", "Other processes", 0.38, "measured", "resident", "RSS: <script>alert(1)</script> 394 MiB"),
      bucket("main_weights", "Model weights", 30, "measured", "pool", "checkpoint size", 29.4, 31.5),
      bucket("drafter_weights", "Drafter weights", 3, "measured", "pool", "incoai/d: unconfirmed (counted on both nodes)"),
      bucket("first_prefill", "First-prefill peak", 2.25, "estimated", "pool", "max_num_batched_tokens 8,192", 1.1, 3.4),
      bucket("kv_one_sequence", "KV: one max-length sequence", 2.24, "measured", "kv")],
    startup: { ok: startupOk, level: startupOk ? "LOW" : "CRITICAL", peak_gib: 119.1, peak_low_gib: 117, peak_high_gib: 122.4, margin_gib: startupOk ? 2.5 : -0.8, source: "estimated", note: "peak during first prefill" },
    one_context: { ok: true, level: "SAFE", kv_space_gib: 68.1, needed_gib: 2.24, source: "measured" },
    full_concurrency: { ok: false, level: "LOW", est_full_length_seqs: 4.2, est_kv_tokens: 1100000, requested_concurrency: 6, source: "calibrated", note: "vLLM serves fewer in parallel" },
    steady_state: { gib: 116.9 }, confidence: { text: "measured inputs: 6/9", unknown: ["Desktop session"] },
    drafter: { placement: "incoai/d: unconfirmed (counted on both nodes)" }, notes: ["the drafter runs with draft_tensor_parallel_size 1"] });
  return { known: true, fits: true, plan: { A: node(false), B: node(true) }, confidence: "measured inputs: 12/18",
    verdicts: { startup: { ok: false }, one_context: { ok: true }, full_concurrency: { ok: false } },
    observed: { startup: { nodes: { A: { footprint_gib: 98.1, min_mem_available_gib: 12.9 } } } } };
}

test("the memory plan shows three verdicts per node and every bucket with its source", () => {
  const c = client();
  const html = c.run(`fitHtml(${JSON.stringify(planFixture())})`);
  assert.match(html, /startup does not fit/);
  assert.equal((html.match(/<b>Startup peak<\/b>/g) || []).length, 2);
  assert.equal((html.match(/<b>One max-length request<\/b>/g) || []).length, 2);
  assert.equal((html.match(/<b>Requested concurrency<\/b>/g) || []).length, 2);
  assert.match(html, /Node A · 121\.6 GiB · vLLM claims 0\.85/);
  assert.match(html, /margin −0\.8 GiB/);
  assert.match(html, /margin \+2\.5 GiB/);
  assert.match(html, /≈ 4\.2 full-length sequences, 6 requested/);
  assert.match(html, /<td>Desktop session<div class="sub">not read yet<\/div><\/td><td class="num">unknown<\/td>/);
  assert.match(html, /tag warn">unknown<\/span>/);
  assert.match(html, /tag good">measured<\/span>/);
  assert.match(html, /tag info">calibrated<\/span>/);
  assert.match(html, /29\.4–31\.5/);
  assert.match(html, /Inside vLLM&#39;s claim/);
  assert.match(html, /unconfirmed \(counted on both nodes\)/);
  assert.match(html, /&lt;script&gt;alert\(1\)&lt;\/script&gt;/);
  assert.doesNotMatch(html, /<script>/);
  assert.match(html, /node A took 98\.1 GiB, lowest MemAvailable 12\.9 GiB/);
  assert.doesNotMatch(html, /256/);
  // a fit from an older controller (no plan) still renders the 0.5 view
  const old = c.run(`fitHtml(${JSON.stringify({ known: true, fits: true, full_concurrency_fits: true, kv_pool_gib_per_node: 50, weights_gib_per_node: 30, budget: { mem_total: 121.6 }, est_kv_tokens: 1000, est_full_context_seqs: 2, context_length: 32768, headroom_gib: 5, level: "SAFE", kv_bytes_per_token_source: "formula" })})`);
  assert.match(old, /fits/);
});

function timelineFixture() {
  return { A: { points: 5, simulated: false, series: { t: [0, 10, 20, 30, 40], mem_available_gib: [15, 110, null, 3.1, 14], mem_free_gib: [12, 108, null, 1, 11] },
    summary: { mem_total_gib: 121.6, min_mem_available_gib: 3.1, min_at_s: 30, min_stage: "loading", footprint_gib: 106.9, max_psi_full_avg10: null, peak_swap_out_pps: 1200,
      marks: [{ stage: "stopping", t: 0 }, { stage: "starting-cluster", t: 12 }, { stage: "loading", t: 14 }, { stage: "failed", t: 40 }],
      oom_events: [{ container: "tsm-<x>", oom_kill: 1, limit_mib: null }] } },
    B: { error: "timeline_read: agent <unreachable>" } };
}

test("the job page draws each node's memory timeline with stage marks and the lowest point", () => {
  const c = client();
  const ev = { profile: "glm", revision_id: "r1", images: [], limits: {}, containers: [], timeline: timelineFixture(),
    classification: { cause: "driver-allocation", confidence: "high", evidence: ["node A tsm-a: 129 NVIDIA <NV_ERR_NO_MEMORY>"] } };
  const html = c.run(`evidenceHtml(${JSON.stringify(ev)})`);
  assert.match(html, /Likely cause: the NVIDIA driver could not allocate memory/);
  assert.match(html, /129 NVIDIA &lt;NV_ERR_NO_MEMORY&gt;/);
  assert.match(html, /<svg class="memtl"/);
  assert.equal((html.match(/<line class="mark/g) || []).length, 4);
  assert.match(html, /<line class="mark failed"/);
  assert.match(html, /<circle class="min"[^>]*><title>lowest MemAvailable 3\.1 GiB at 30 s \(loading\)<\/title>/);
  // a missing reading breaks the line instead of dropping to 0
  const path = html.match(/<path class="line" d="([^"]+)"/)[1];
  assert.equal((path.match(/M/g) || []).length, 2);
  assert.match(html, /memory pressure: unknown/);
  assert.match(html, /tsm-&lt;x&gt;: oom_kill 1/);
  assert.match(html, /Node B: no memory timeline \(timeline_read: agent &lt;unreachable&gt;\)/);
  assert.match(html, /unknown on a GB10/);
  // evidence without containers is still shown; without anything it is not
  assert.equal(c.run(`evidenceHtml({containers: []})`), "");
  // a successful switch shows its startup curve
  const ok = c.run(`jobHtml(${JSON.stringify({ job_id: "act-0123456789", kind: "activation", state: "completed", created_at: 0, steps: [],
    payload: { profile: "glm", startup_timeline: { nodes_data: { A: timelineFixture().A } } } })})`);
  assert.match(ok, /<h2>Startup memory<\/h2>/);
  assert.match(ok, /the new model took 106\.9 GiB/);
  assert.match(c.run("memTimelineSvg({t:[0], mem_available_gib:[1]}, {})"), /Not enough MemAvailable readings/);
});

test("an activation carries a request id and the deployment the browser saw", () => {
  const c = client();
  const first = c.run("activationBody()");
  assert.match(first.request_id, /^gui-[0-9a-f]{16}$/);
  assert.equal("expected_active" in first, false);            // nothing seen yet: no precondition
  c.run("S.seenActive = null");
  assert.equal(c.run("activationBody()").expected_active, null);
  c.run("S.seenActive = 'glm-r1-abc'");
  const b = c.run("activationBody()");
  assert.equal(b.expected_active, "glm-r1-abc");
  assert.notEqual(b.request_id, first.request_id);
});

test("a recipe with modes asks which one to import, and shows what each measured", async () => {
  const c = client();
  c.run(`
    var shown;
    modal = async options => { shown = options; return { value: 'go', root: { querySelector: () => ({ value: 'throughput' }) } }; };
  `);
  const recipe = { name: "glm", title: "GLM <fast>", default_mode: "latency", modes: [
    { name: "latency", title: "Low latency", description: "MTP drafter", measured: { decode_tok_s: 61 } },
    { name: "throughput", title: "Throughput", description: "no drafter", measured: {} }] };
  c.context.recipe = recipe;
  assert.equal(await c.run("chooseRecipeMode(recipe)"), "throughput");
  const body = c.run("shown.body"), title = c.run("shown.title");
  assert.match(title, /GLM <fast>/);                       // modal() escapes the title itself
  assert.match(body, /decode tok s: 61/);
  assert.match(body, /Not measured yet/);
  assert.match(body, /value="latency" checked/);
  assert.equal(await c.run("chooseRecipeMode({modes:[{name:'only'}]})"), "");          // one mode: no question
  assert.equal(await c.run("chooseRecipeMode(undefined)"), "");
  c.run("modal = async () => ({ value: null })");
  assert.equal(await c.run("chooseRecipeMode(recipe)"), null);                          // cancelled
});

test("sharing a result previews the exact document and sends only when switched on", async () => {
  const c = client();
  c.run(`
    var calls = [], modals = [], toasts = [], reportsOn = false;
    api = async (method, path, body) => { calls.push({ method, path, body });
      if (path.startsWith('/api/v1/cookbook/report/')) return { enabled: reportsOn, url: 'https://r.example/ts', report: { format: 'twinspark-report/1', recipe: 'glm', comment: '<b>x</b>' } };
      return { ok: true }; };
    formBox = async () => ({ outcome: 'works', comment: 'fine', anonymous: true });
    busy = async (el, fn) => fn();
    toast = (m) => toasts.push(m);
    modal = async (o) => { modals.push(o); const a = o.actions[o.actions.length - 1]; if (a.validate) await a.validate(); return { value: a.value }; };
  `);
  assert.equal(await c.run("shareResultFlow('glm-tp', null)"), null);
  let calls = JSON.parse(c.run("JSON.stringify(calls)"));
  assert.deepEqual(calls.map(x => x.path), ["/api/v1/cookbook/report/glm-tp?outcome=works&comment=fine&anonymous=true"]);
  assert.match(c.run("modals[0].body"), /Community reports are off/);
  assert.match(c.run("modals[0].body"), /&lt;b&gt;x&lt;\/b&gt;/);              // the preview is escaped
  c.run("calls = []; modals = []; reportsOn = true");
  assert.equal(await c.run("shareResultFlow('glm-tp', null)"), "sent");
  calls = JSON.parse(c.run("JSON.stringify(calls)"));
  assert.deepEqual(calls.map(x => x.method + " " + x.path.split("?")[0]), ["GET /api/v1/cookbook/report/glm-tp", "POST /api/v1/cookbook/report"]);
  assert.equal(calls[1].body.report.recipe, "glm");
});

test("community totals and the catalog line read well and escape what the server sent", () => {
  const c = client();
  assert.equal(c.run("communityLine(undefined)"), "");
  const line = c.run(`communityLine({reports: 12, success_rate: 0.833, median_tok_s: 811.6, top_changes: [{field: 'advanced.max_num_seqs', value: '<8>', count: 4}]})`);
  assert.match(line, /12 reports · 83 % work · median 812 tok\/s/);
  assert.match(line, /max_num_seqs = &lt;8&gt; \(4×\)/);
  assert.match(c.run("catalogLine({enabled: false})"), /catalog is off/);
  const cat = c.run("catalogLine({enabled: true, fetched_at: 1, new: ['a'], updated: ['b', 'c'], last_error: '<x>'})");
  assert.match(cat, /1 new, 2 updated/);
  assert.match(cat, /&lt;x&gt;/);
});

test("the playground parses streamed events, measures as an app would, and writes curl without a key", () => {
  const c = client();
  const parsed = JSON.parse(c.run(`JSON.stringify(sseEvents('data: {"a":1}\\n\\ndata: [DONE]\\n\\ndata: {"b"'))`));
  assert.deepEqual(parsed, { events: ['{"a":1}', "[DONE]"], rest: 'data: {"b"' });
  assert.deepEqual(JSON.parse(c.run(`JSON.stringify(sseEvents(': keep-alive\\r\\n\\r\\ndata: x\\r\\n\\r\\n'))`)).events, ["x"]);
  const st = JSON.parse(c.run("JSON.stringify(playgroundStats({t0: 0, first: 250, end: 2250, usage: {completion_tokens: 101, prompt_tokens: 12}, chunks: 90}))"));
  assert.deepEqual(st, { ttft_ms: 250, tok_s: 50, completion_tokens: 101, prompt_tokens: 12, total_ms: 2250, estimated: false });
  const counted = JSON.parse(c.run("JSON.stringify(playgroundStats({t0: 0, first: null, end: 100, usage: null, chunks: 0}))"));
  assert.equal(counted.ttft_ms, null); assert.equal(counted.tok_s, null); assert.equal(counted.estimated, true);
  const body = JSON.parse(c.run("JSON.stringify(playgroundRequest('coder', [{role:'user', content:'hi'}], {temperature: '0.2', max_tokens: '', top_p: 'x'}))"));
  assert.deepEqual(body, { model: "coder", messages: [{ role: "user", content: "hi" }], stream: true, stream_options: { include_usage: true }, temperature: 0.2 });
  const curl = c.run(`playgroundCurl('http://spark:8000/v1/', {model: 'coder', messages: [{role: 'user', content: "it's"}], stream: true})`);
  assert.match(curl, /^curl http:\/\/spark:8000\/v1\/chat\/completions/);
  assert.match(curl, /Bearer \$TWINSPARK_API_KEY/);
  assert.match(curl, /"stream": false/);
  assert.match(curl, /it'\\''s/);                                    // quoted for the shell
  assert.doesNotMatch(curl, /stream_options/);
});

test("the playground asks a picture or video model with the recipe's settings unless told otherwise", () => {
  const c = client();
  const ask = (kind, st) => JSON.parse(c.run(`JSON.stringify(playgroundMediaRequest('${kind}', '${kind}', ${JSON.stringify(st)}))`));
  assert.deepEqual(ask("image", { prompt: "a cat" }), { path: "/v1/images/generations", fields: { model: "image", prompt: "a cat", size: "1024x1024" } });
  assert.deepEqual(ask("image", { prompt: "x", size: "512x512", steps: "4", seed: "0" }).fields, { model: "image", prompt: "x", size: "512x512", num_inference_steps: 4, seed: 0 });
  assert.deepEqual(ask("image", { prompt: "x", steps: "-1", seed: "1; x" }).fields, { model: "image", prompt: "x", size: "1024x1024" });
  // a phone's photo is redrawn at about a megapixel in its own shape, not at 12
  assert.deepEqual(ask("image", { prompt: "x", picture: { width: 4000, height: 3000 } }), { path: "/v1/images/edits", fields: { model: "image", prompt: "x", size: "1184x880" } });
  const clip = ask("video", { prompt: "a boat", seconds: "3", picture: { width: 10, height: 10 } });
  assert.deepEqual(clip, { path: "/v1/videos", fields: { model: "video", prompt: "a boat", num_frames: 73, fps: 24 } });
  for (const s of ["2", "3", "5"]) assert.equal((ask("video", { prompt: "x", seconds: s }).fields.num_frames - 1) % 8, 0);
  for (const [size] of JSON.parse(c.run("JSON.stringify(playgroundSizes('video'))")).slice(1)) assert.deepEqual(size.split("x").map(v => v % 32), [0, 0]);
});

test("a picture or clip as curl keeps the key out and quotes the prompt", () => {
  const c = client();
  const curl = (kind, fields, path, pic) => c.run(`playgroundMediaCurl('http://spark:8000/v1/', '${kind}', ${JSON.stringify({ path, fields })}, ${pic})`);
  const one = curl("image", { model: "image", prompt: "it's a cat" }, "/v1/images/generations", false);
  assert.match(one, /^curl http:\/\/spark:8000\/v1\/images\/generations/);
  assert.match(one, /Bearer \$TWINSPARK_API_KEY/); assert.match(one, /it'\\''s a cat/); assert.match(one, /base64 -d > picture\.png/);
  const clip = curl("video", { model: "video", prompt: "@/etc/passwd" }, "/v1/videos", true);
  assert.match(clip, /--form-string 'prompt=@\/etc\/passwd'/);              // never read as a file by curl
  assert.match(clip, /-F 'input_reference=@start\.png'/); assert.match(clip, /videos\/<id>\/content -o clip\.mp4/);
});

test("a speech model is asked for sound, with a voice and a style only when chosen", () => {
  const c = client();
  const ask = (st) => JSON.parse(c.run(`JSON.stringify(playgroundMediaRequest('audio', 'speech', ${JSON.stringify(st)}))`));
  assert.deepEqual(ask({ prompt: "Hi", voice: "", language: "", style: "", steps: "4", seed: "1", size: "512x512" }),
    { path: "/v1/audio/speech", fields: { model: "speech", input: "Hi", response_format: "wav" } });
  assert.deepEqual(ask({ prompt: "Moin", voice: "ryan", language: "German", style: "calm" }).fields,
    { model: "speech", input: "Moin", response_format: "wav", voice: "ryan", language: "German", instructions: "calm" });
  const curl = c.run(`playgroundMediaCurl('http://spark:8000/v1/', 'audio', playgroundMediaRequest('audio', 'speech', {prompt: "it's six"}))`);
  assert.match(curl, /^curl http:\/\/spark:8000\/v1\/audio\/speech/); assert.match(curl, /it'\\''s six/); assert.match(curl, /-o speech\.wav$/);
  const html = c.run(`playgroundResultHtml({kind: 'audio', state: 'done', url: 'blob:x', prompt: '<i>', alias: 'speech · ryan', seconds: 2}, 0)`);
  assert.match(html, /<audio src="blob:x" controls>/); assert.match(html, /&lt;i&gt;/); assert.doesNotMatch(html, /start picture/);
  assert.match(c.run("mediaTag('audio')"), /makes speech/); assert.equal(c.run("mediaTag('scent')"), "");
});

test("the playground's results are escaped, and clips in the making are found again after a reload", () => {
  const c = client();
  const html = c.run(`playgroundResultHtml({kind: 'image', state: 'done', url: 'blob:x', prompt: '<b>"hi"</b>', alias: '<a>', seconds: 9.5}, 0)`);
  assert.doesNotMatch(html, /<b>"hi"/); assert.match(html, /&lt;a&gt; · 9\.5 s/); assert.match(html, /Use as start picture/);
  assert.match(c.run(`playgroundResultHtml({kind: 'video', state: 'failed', error: '<x>', prompt: 'p'}, 0)`), /&lt;x&gt;/);
  assert.match(c.run(`playgroundResultHtml({kind: 'video', state: 'working', id: 'v', prompt: 'p'}, 2)`), /pg-media-cancel" data-i="2"/);
  c.run(`rememberClips([{id: 'v1', state: 'working', alias: 'video', prompt: 'p', at: 5}, {id: 'v2', state: 'done'}, {state: 'working', kind: 'image'}])`);
  assert.deepEqual(JSON.parse(c.run("JSON.stringify(rememberedClips())")).map(r => [r.id, r.kind, r.state, r.at]), [["v1", "video", "working", 5]]);
});

test("the playground is in the navigation before Integrations", () => {
  const c = client();
  const nav = JSON.parse(c.run("JSON.stringify(NAV.map(n => n[0]))"));
  assert.equal(nav.indexOf("playground") + 1, nav.indexOf("integrations"));
});

test("the playground exports the conversation as Markdown and as JSON", () => {
  const c = client();
  c.run(`var pgState = {system: "Be brief.\\nNo lists.", temperature: "0.2", max_tokens: "", columns: []};
         var pgCols = [{alias: "coder", turns: [{role: "user", content: "Hi <b>"}, {role: "assistant", content: "Hello.", reasoning: "greet", stats: {ttft_ms: 250, tok_s: 50, completion_tokens: 3, estimated: false, total_ms: 1250}}]},
                       {alias: "helper", turns: [{role: "user", content: "Hi <b>"}, {role: "assistant", content: "", error: "stopped"}]}];
         var when = new Date("2026-11-02T09:30:00Z");`);
  const md = c.run("playgroundMarkdown(pgState, pgCols, when)");
  assert.match(md, /^# TwinSpark playground · 2026-11-02 09:30 UTC/);
  assert.match(md, /Settings: temperature 0\.2\n/);
  assert.match(md, /> Be brief\.\n> No lists\./);
  assert.match(md, /## coder\n\n\*\*You\*\*\n\nHi <b>\n\n\*\*coder\*\*/);
  assert.match(md, /<details><summary>Reasoning<\/summary>\n\ngreet/);
  assert.match(md, /_TTFT 250 ms · 50 tok\/s · 3 tokens · 1\.3 s_/);
  assert.match(md, /## helper[\s\S]*> error: stopped/);
  assert.doesNotMatch(md, /\n{3}/);
  const doc = JSON.parse(c.run("playgroundJson(pgState, pgCols, when)"));
  assert.equal(doc.format, "twinspark-playground/1");
  assert.deepEqual(doc.params, { temperature: 0.2 });
  assert.equal(doc.columns[0].messages[1].reasoning, "greet");
  assert.equal(doc.columns[0].messages[1].stats.tok_s, 50);
  assert.equal(doc.columns[1].messages[1].error, "stopped");
  const one = c.run("playgroundMarkdown(pgState, [pgCols[0]], when)");
  assert.doesNotMatch(one, /## coder/);                                  // one model: no per-model heading
});

test("the Updates page shows TwinSpark versions, problems and progress, escaped", () => {
  const c = client();
  const info = `{versions: {controller: "0.8.0", A: "0.8.0", B: "0.7.1"}, behind: ["A", "B"], available: true, ready: true,
    release: {latest: "0.8.1", published_at: "2026-11-01T10:00:00Z", html_url: "https://github.com/ChopCookies/Twinspark-Manager/releases/tag/v0.8.1", notes: "<script>x</script>"},
    problems: [], order: ["B", "A"], note: "Updates node B first, then node A.", dry_run: false}`;
  const html = c.run(`tsmUpdateHtml(${info}, {state: "idle"})`);
  assert.match(html, /Node B<\/b><span>0\.7\.1 → 0\.8\.1/);
  assert.match(html, /Update both Sparks to 0\.8\.1/);
  assert.match(html, /href="https:\/\/github\.com\/ChopCookies\/Twinspark-Manager\/releases\/tag\/v0\.8\.1"/);
  assert.match(html, /&lt;script&gt;/);
  assert.doesNotMatch(html, /data-act="tsm-start" disabled/);
  const blocked = c.run(`tsmUpdateHtml({...${info}, ready: false, problems: ["node B: <old>"], release: {latest: "0.8.1", html_url: "javascript:alert(1)"}}, null)`);
  assert.match(blocked, /node B: &lt;old&gt;/);
  assert.match(blocked, /data-act="tsm-start" disabled/);
  assert.doesNotMatch(blocked, /javascript:/);                          // only a GitHub release page is linked
  const failed = c.run(`tsmUpdateProgress({state: "failed", order: ["B", "A"], index: 0, nodes: {B: {state: "rolled_back"}}, target: {version: "0.8.1"}, error: "node B: <x>"})`);
  assert.match(failed, /rolled_back/);
  assert.match(failed, /node B: &lt;x&gt;/);
  assert.match(failed, /Nothing is held/);
  const done = c.run(`tsmUpdateProgress({state: "completed", order: ["B", "A"], index: 2, target: {version: "0.8.1"}})`);
  assert.match(done, /Both Sparks run TwinSpark 0\.8\.1/);
  assert.match(done, /data-act="tsm-reload"/);
});

test("the Mods page offers a recipe's pinned patch and shows what it is before installing", () => {
  const c = client();
  const html = c.run(`missingModsHtml([{name: "glm53-sm121-sparse-attn", profiles: ["glm-a"], pinned_by: ["glm-a"]},
                                        {name: "hand<made>", profiles: ["x"], pinned_by: []}])`);
  assert.match(html, /data-act="pinned" data-name="glm53-sm121-sparse-attn" data-profile="glm-a"/);
  assert.match(html, /Install pinned patch/);
  assert.match(html, /import-eugr ~\/spark-vllm-docker --only hand&lt;made&gt;/);     // only the unpinned one
  assert.doesNotMatch(html, /--only glm53/);
  const commit = "e6dcb04852aa469ad7b17c7156cabeae0f46f497";
  const view = c.run(`pinnedPatchHtml({name: "fix", state: "missing", matches_recipe: null,
    nodes: {A: {present: true, hash: "sha256:abcdef0123456789", matches_recipe: false}, B: {present: false}},
    artifact: {repo: "owner/repo", commit: "${commit}", path: "docker/x.py", sha256: "${"8".repeat(64)}",
      target: "/usr/lib/x.py", license: "Apache-2.0", why: "<b>long</b> decodes",
      review_url: "https://github.com/owner/repo/blob/${commit}/docker/x.py"}})`);
  assert.match(view, /owner\/repo @ e6dcb04852aa/);
  assert.match(view, /Apache-2\.0/);
  assert.match(view, /&lt;b&gt;long&lt;\/b&gt;/);
  assert.match(view, /href="https:\/\/github\.com\/owner\/repo\/blob\/e6dcb/);
  assert.match(view, /missing on a node/);
  assert.match(view, /Node A: abcdef01 — other content · Node B: missing/);
  const unsafe = c.run(`pinnedPatchHtml({name: "f", state: "installed", nodes: {}, artifact: {review_url: "javascript:alert(1)"}})`);
  assert.doesNotMatch(unsafe, /javascript:/);                          // only a pinned GitHub blob link is shown
});

test("no published release is information, not a connection error", () => {
  const c = client();
  const none = c.run(`tsmUpdateHtml({versions: {A: "0.8.0", B: "0.8.0"}, behind: [], release: {}, problems: [], order: ["B", "A"], note: "n",
    release_state: "none-published", release_error: "no TwinSpark release is published on GitHub yet"}, null)`);
  assert.match(none, /callout info/);
  assert.match(none, /No release published yet/);
  assert.doesNotMatch(none, /callout warn/);
  const down = c.run(`tsmUpdateHtml({versions: {A: "0.8.0"}, behind: [], release: {}, problems: [], order: ["A"], note: "n",
    release_state: "unreachable", release_error: "GitHub is not reachable from node A: <ConnectError>"}, null)`);
  assert.match(down, /callout warn/);
  assert.match(down, /&lt;ConnectError&gt;/);
});

test("a kit serving through the gateway shows on the dashboard and Stop ends it", () => {
  const c = client();
  const st = "{external:{kit:'mia-qwen3.8-flash-next-tensorfold', title:'Qwen3.8 <TensorFold>', state:'serving', aliases:['default','qwen'], url:'http://127.0.0.1:8888', served:'Qwen3.8-Flash-Next', since:0}, routes:[], nodes:{}}";
  const html = c.run(`dashboardHtml(${st}, {}, [], null)`);
  assert.match(html, /Qwen3.8 &lt;TensorFold&gt;/);
  assert.match(html, /model: qwen/);
  assert.match(html, /tsm kit start mia-qwen3.8-flash-next-tensorfold/);
  assert.match(html, /data-act="stop" >/);                 // Stop is enabled
  assert.doesNotMatch(html, /Nothing is serving|New here\?/);
  const idle = c.run("dashboardHtml({routes:[], nodes:{}}, {}, [], null)");
  assert.match(idle, /data-act="stop" disabled/);
});

test("a serving kit's own container is not flagged as a foreign engine on its node card", () => {
  const c = client();
  const hw = "{hostname:'spark-a', foreign_inference:[{name:'qwen38-fn-tf'}]}";
  const kit = "{kit:'mia-qwen3.8-flash-next-tensorfold', containers:{A:'qwen38-fn-tf', B:'qwen38-fn-tf'}}";
  assert.doesNotMatch(c.run(`nodeCard('A', ${hw}, {}, ${kit})`), /foreign vLLM/);
  assert.match(c.run(`nodeCard('A', ${hw}, {}, null)`), /foreign vLLM/);              // no kit serving: a warning
  const other = "{hostname:'spark-a', foreign_inference:[{name:'qwen38-fn-tf'}, {name:'someones-vllm'}]}";
  assert.match(c.run(`nodeCard('A', ${other}, {}, ${kit})`), /foreign vLLM/);         // something else runs too
});

test("the SSD session checkbox defaults off and persists per kit and connection across preparation", async () => {
  const c = client();
  c.run(`
    var localStorage = sessionStorage, sent = [], dialog, selected;
    var k = {name:"mia-deepseek-v4.1-flash-1214", title:"1214", revision:"abc", port:8888, vision_container:"vision"};
    var ws = {connection:"home", worker:"spark@10.0.0.2", fabric_peer:"10.0.0.2"};
    route = () => {};
    api = async (method,path,body) => { sent.push(body); return {}; };
    modal = async options => {
      dialog = options.body;
      const root = {querySelector: id => {
        const tag = dialog.split('id="' + id.slice(1) + '"')[1].split('>')[0];
        const checked = id === "#f-ssd_session_cache" && selected !== undefined ? selected : tag.includes("checked");
        return {checked, value: (tag.match(/value="([^"]*)"/) || [,""])[1]};
      }};
      return {value: await options.actions[1].validate(root)};
    };
  `);
  const launch = () => c.run("runKit(k, ws, 'start', S.gen, true)");
  await launch();
  assert.match(c.context.dialog, /SSD session caching on both Sparks/);
  assert.match(c.context.dialog, /aria-describedby="help-ssd_session_cache"/);
  assert.match(c.context.dialog, /64 GiB per Spark/);
  assert.equal(c.context.sent.at(-1).settings.ssd_session_cache, false);
  c.context.selected = true;
  await launch();
  assert.equal(c.context.sent.at(-1).settings.ssd_session_cache, true);
  await c.run("runKit(k, ws, 'prepare', S.gen, true)");
  assert.doesNotMatch(c.context.dialog, /f-ssd_session_cache/);
  assert.equal(c.context.sent.at(-1).settings.ssd_session_cache, undefined);
  c.context.selected = undefined;
  await launch();
  assert.equal(c.context.sent.at(-1).settings.ssd_session_cache, true);
  await c.run("runKit(k, {...ws,connection:'other'}, 'start', S.gen, true)");
  assert.equal(c.context.sent.at(-1).settings.ssd_session_cache, false);
  await c.run("runKit({...k, prepared_settings:{parallel:2,pool_tokens:1048576,ssd_session_cache:true,worker:'bad'}}, {...ws,connection:'other'}, 'start', S.gen, true)");
  assert.equal(c.context.sent.at(-1).settings.parallel, 2);
  assert.equal(c.context.sent.at(-1).settings.pool_tokens, 1048576);
  assert.equal(c.context.sent.at(-1).settings.worker, "spark@10.0.0.2");
  assert.equal(c.context.sent.at(-1).settings.ssd_session_cache, false);
  await c.run("runKit({...k,name:'other'}, ws, 'start', S.gen)");
  assert.doesNotMatch(c.context.dialog, /f-ssd_session_cache/);
  assert.equal(c.context.sent.at(-1).settings.ssd_session_cache, undefined);
  c.context.selected = false;
  await launch();
  assert.equal(c.context.sent.at(-1).settings.ssd_session_cache, false);
});

test("the workstation offers managed kits only with matching SSH and controller pins", () => {
  const c = client();
  c.run(`var kit = {name:"mia-1214", title:"<1214>", revision:"abc", model:"exl3", engine:"TensorFold",
    repo:"https://github.com/MiaAI-Lab/model", requirements:[], notes:[], aliases:["deepseek"]};
    var pair = {managed_protocol:1}, ws = {pins:{"mia-1214":"abc"}, ssh:true}`);
  const html = c.run("kitCard(kit, pair, ws)");
  assert.match(html, /&lt;1214&gt;/);
  assert.match(html, /data-step="prepare"/);
  assert.match(html, /data-step="start"/);
  for (const arg of ["null", "{...ws,ssh:false}", "{...ws,pins:{}}"]) {
    assert.doesNotMatch(c.run(`kitCard(kit,pair,${arg})`), /data-step=/);
  }
  assert.doesNotMatch(c.run("kitCard(kit,{},ws)"), /data-step=/);
  assert.match(c.run("kitCard(kit,{...pair,external:{kit:kit.name,state:'serving'}},ws)"), /kit-stop/);
  for (const [enabled, mode] of [[false, "RAM only"], [true, "RAM and SSD"]]) {
    const active = c.run(`kitCard(kit,{...pair,external:{kit:kit.name,state:'serving',ssd_session_cache:${enabled}}},ws)`);
    assert.ok(active.includes(mode));
  }
  assert.doesNotMatch(c.run("nodeCard('A',{foreign_inference:[{name:'vision'}]}, {}, {sidecars:{A:'vision'}})"), /foreign vLLM/);
  assert.match(c.run("clientStates({states:{client_connected:true},node:{model:{ready:true,kit:'mia-1214'}}})[2][2]"), /mia-1214 serving/);
  const connection = c.run("integrationAliasHtml({alias:'deepseek',kit:'mia-1214',status:'serving',context_length:1048576})");
  assert.match(connection, /#\/cookbook\/kits/);
  assert.doesNotMatch(connection, /#\/profiles\//);
});

test("Model files separates Mia's files from Hub snapshots and protects active and manual data", () => {
  const c = client();
  c.context.kit = {kit:"mia-1214", name:"DeepSeek", model:"Mia-AiLab/test", size_bytes:3 * 2 ** 30,
    nodes:{A:{managed:true, size_bytes:2 ** 30, groups:[{label:"Weights", path:"~/<folder>", size_bytes:2 ** 30}]},
           B:{managed:true, size_bytes:2 ** 31, groups:[{label:"SSD sessions", path:"~/.cache/test", size_bytes:2 ** 31}]}}};
  assert.equal(c.run("kitFilesHtml(undefined, ['A'])"), "");
  const html = c.run("kitFilesHtml([kit], ['A','B'])");
  assert.match(html, /3\.0 GiB total/);
  assert.match(html, /Node A.*1\.0 GiB/);
  assert.match(html, /Node B.*2\.0 GiB/);
  assert.match(html, /Clear SSD sessions/);
  assert.match(html, /Remove model/);
  assert.match(html, /&lt;folder&gt;/);
  assert.doesNotMatch(html, /<folder>|data-act="stage"|data-act="delete"/);
  const blocked = c.run("kitFilesHtml([{...kit, blocked:'Stop first', active:true}], ['A','B'])");
  assert.equal((blocked.match(/disabled/g) || []).length, 2);
  assert.match(blocked, /Stop first/);
  assert.doesNotMatch(c.run("kitFilesHtml([{...kit, blocked:'Read-only', nodes:{A:{...kit.nodes.A, managed:false}}}], ['A'])"), /kit-remove/);
});

test("kit removal uses the paired preview, asks for confirmation and ignores stale pages", async () => {
  const c = client();
  c.run("S.gen=3; var calls=[], yes=false, options; toast=()=>{}; confirmBox=async (t,b,o)=>{options=o;return yes};" +
    "api=async (method,path,req)=>{calls.push({path,req});return {results:{A:{groups:[]}, B:{groups:[]}},stamps:{A:'123',B:'456'}}}");
  await c.run("removeKitFiles('deepseek','all',3)");
  assert.equal(c.run("calls.length"), 1);
  assert.equal(c.run("options.typed"), "DELETE");
  await c.run("yes=true; removeKitFiles('deepseek','sessions',3)");
  assert.equal(c.run("calls.length"), 3);
  assert.equal(c.run("calls[2].path"), "/api/v1/models/files/kits/delete");
  assert.deepEqual(JSON.parse(c.run("JSON.stringify(calls[2].req)")), {
    kit:"deepseek", scope:"sessions", preview:false, confirm:"deepseek", stamps:{A:"123", B:"456"}});
  await c.run("removeKitFiles('deepseek','all',2)");
  assert.equal(c.run("calls.length"), 4);
  assert.equal(c.run("calls[3].req.preview"), true);
});
