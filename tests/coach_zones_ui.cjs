// Ejecutar: node tests/coach_zones_ui.cjs (usa jsdom ya instalado con MIRA).
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { JSDOM } = require(require.resolve('jsdom', { paths: [path.resolve(__dirname, '../mira')] }));
const template = fs.readFileSync(path.resolve(__dirname, '../src/coach_zones.html'), 'utf8');
const model = { version: 1, source_sha256: 'abc123', source_run_id: 'run', fps: 30,
  scope: 'player_position_at_candidate_contact', half_court: false, video: 'match.mp4',
  events: [
    { id: 'abc:0', frame: 30, source_index: 0, time_s: 1, track_id: 7, proposed: {zone6:'A6',zone9:'A8'} },
    { id: 'abc:1', frame: 60, source_index: 1, time_s: 2, proposed: null },
  ] };
function open(saved) {
  return new JSDOM(template.replace('__COACH_DATA__', JSON.stringify(model)), {
    url: 'http://localhost:3000/clara/coach-zones.html', runScripts: 'dangerously',
    beforeParse(w) {
      w.HTMLMediaElement.prototype.pause = function() {};
      w.HTMLMediaElement.prototype.play = function() { return Promise.resolve(); };
      Object.defineProperty(w.HTMLMediaElement.prototype, 'readyState', {get:()=>1});
      Object.defineProperty(w.HTMLMediaElement.prototype, 'duration', {get:()=>60});
      if(saved) w.localStorage.setItem('clara-coach-zones-v1:abc123',saved);
    }
  });
}
const dom=open(), w=dom.window, doc=w.document, $=id=>doc.getElementById(id);
assert.equal(doc.querySelectorAll('.zone').length,18);
assert.match($('selected').textContent,/A8/);
doc.querySelector('[data-zone="B9"]').click();
$('confirm').click();
let saved=JSON.parse(w.localStorage.getItem('clara-coach-zones-v1:abc123'));
assert.deepEqual(saved.reviews[0],{event_id:'abc:0',status:'corrected',zone9:'B9',zone6:'B1'});
assert.match($('moment').textContent,/Momento 2/);
assert.equal($('confirm').disabled,true);
// Leaving it for later must not manufacture a review.
$('later').click();
assert.equal(JSON.parse(w.localStorage.getItem('clara-coach-zones-v1:abc123')).reviews.length,1);
$('reject').click();
saved=JSON.parse(w.localStorage.getItem('clara-coach-zones-v1:abc123'));
assert.equal(saved.reviews[1].status,'not_contact');
assert.equal(saved.reviews[1].zone9,null);
assert.match($('moment').textContent,/Terminaste/);
assert.throws(()=>w.validate({...saved,source_sha256:'otro'}),/otro archivo/);
assert.throws(()=>w.validate({...saved,video_time_offset_s:300}),/otro inicio/);
assert.throws(()=>w.validate({...saved,reviews:[{event_id:'abc:0',status:'confirmed',zone9:'B9'}]}),/no coincide/);
// Same-frame contacts need separate review identities; foreign IDs cannot be imported.
assert.throws(()=>w.validate({...saved,reviews:[{event_id:'foreign',status:'corrected',zone9:'A8'}]}),/inválidos/);
const restored=open(JSON.stringify(saved));
assert.match(restored.window.document.getElementById('moment').textContent,/Terminaste/);
restored.window.close();
$('filter').value='all';$('filter').dispatchEvent(new w.Event('change'));
$('undo').click();
assert.equal(JSON.parse(w.localStorage.getItem('clara-coach-zones-v1:abc123')).reviews.length,1);
dom.window.close();
console.log('Coach UI: corrección, seis/nueve zonas, pendientes, descarte, restauración y procedencia OK.');
