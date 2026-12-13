import test from 'node:test';
import assert from 'node:assert/strict';
import type { Graph, GraphNode } from '../frontend/src/types.ts';
import {cardKey, layoutArchitecture, type ArchitectureExportOptions, type Panel, type CardSize} from '../frontend/src/workbench/architectureSvg.ts';
const opts: ArchitectureExportOptions={path:[],depth:0,direction:'LR',theme:'light',labels:false};
function fixture(branch=false) {
  const nodes:GraphNode[]=Array.from({length:8},(_,i)=>({id:`n${i}`,type:'architecture',position:{x:0,y:0},data:{kind:'linear',label:`Node ${i}`,params:{out:128},...(i===1||i===6?{share:'tied'}:{})}}));
  const graph:Graph={nodes,edges:nodes.slice(1).map((n,i)=>({id:`e${i}`,source:nodes[i].id,target:n.id}))};
  if(branch)graph.edges.push({id:'skip',source:'n0',target:'n3'});
  const panel:Panel={path:[],graph,title:'Model root',number:1,children:new Map()};
  const sizes=new Map<string,CardSize>(nodes.map(n=>[cardKey(panel,n),{width:300,height:260,handles:{'source:out':{x:300,y:130},'target:a':{x:0,y:130},'source:weights-out':{x:150,y:0},'target:weights-in':{x:150,y:0}}}]));
  return {panel,sizes};
}

test('slide export folds a linear model without dropping the weight tie',()=>{
  const {panel,sizes}=fixture();
  const natural=layoutArchitecture([panel],sizes,opts,null);
  const slide=layoutArchitecture([panel],sizes,{...opts,format:'slide'},null);
  assert.equal(slide.width*9,slide.height*16);
  assert(slide.width<natural.width);
  assert(slide.panels[0].positions.get('n0')!.y<slide.panels[0].positions.get('n7')!.y);
  assert.deepEqual(slide.panels[0].edges.map(e=>e.id).sort(),natural.panels[0].edges.map(e=>e.id).sort());
  for(const [id,p] of slide.panels[0].positions) {
    assert(p.x>=0&&p.y>=0,id);
    assert(p.x+300<=slide.panels[0].width,id);
    assert(p.y+260<=slide.panels[0].height,id);
  }
});
test('slide export preserves branching graphs and all their edges',()=>{
  const {panel,sizes}=fixture(true);
  const natural=layoutArchitecture([panel],sizes,opts,null);
  const slide=layoutArchitecture([panel],sizes,{...opts,format:'slide'},null);
  assert.equal(slide.width*9,slide.height*16);
  assert.deepEqual(slide.panels[0].positions,natural.panels[0].positions);
  assert.deepEqual(slide.panels[0].edges,natural.panels[0].edges);
});
