"""Build a file:// compatible demo from the trained model."""
import json
from model import ROOT, load_model


def main():
    page = (ROOT / "index.html").read_text(encoding="utf-8")
    start_redirect = page.index('<script>')
    end_redirect = page.index('</script>', start_redirect) + len('</script>')
    page = page[:start_redirect] + page[end_redirect:]
    model = json.dumps(load_model(), ensure_ascii=True).replace("<", "\\u003c")
    inference = """
const localModel = MODEL_PLACEHOLDER;
function localPredict(message) {
 const vocab=new Set(localModel.vocabulary), words=new Map();
 for(const word of message.toLowerCase().match(/[a-z]+/g)||[]){
  if(vocab.has(word))words.set(word,(words.get(word)||0)+1);
 }
 const labels=Object.keys(localModel.documents), scores={}, terms={};
 const total=Object.values(localModel.documents).reduce((a,b)=>a+b,0);
 for(const label of labels){
  const counts=localModel.counts[label];
  const denominator=Object.values(counts).reduce((a,b)=>a+b,0)+localModel.alpha*vocab.size;
  terms[label]={};
  let score=Math.log(localModel.documents[label]/total);
  for(const [word,freq] of words){
   const term=freq*Math.log(((counts[word]||0)+localModel.alpha)/denominator);
   terms[label][word]=term;score+=term;
  }
  scores[label]=score;
 }
 labels.sort((a,b)=>scores[b]-scores[a]);
 const winner=labels[0], rival=labels[1]||winner, maximum=scores[winner];
 const weights=Object.fromEntries(labels.map(label=>[label,Math.exp(scores[label]-maximum)]));
 const sum=Object.values(weights).reduce((a,b)=>a+b,0);
 const probabilities=Object.fromEntries(labels.map(label=>[label,weights[label]/sum]));
 const evidence=[...words.keys()].map(word=>({word,weight:terms[winner][word]-terms[rival][word]}))
  .sort((a,b)=>b.weight-a.weight).slice(0,6).filter(item=>item.weight>0);
 const ranked=Object.values(probabilities).sort((a,b)=>b-a);
 const normalized=" "+(message.toLowerCase().match(/[a-z]+/g)||[]).join(" ")+" ";
 const detected=Object.entries(localModel.intent_cues).filter(([label,cues])=>
  cues.some(cue=>normalized.includes(" "+cue+" ")));
 let reason=null;
 if(!words.size)reason="No recognized words";
 else if(detected.length>1)reason="Multiple intent cues";
 else if(words.size<2||!evidence.length||evidence[0].weight<0.5)reason="Too little evidence";
 else if(ranked[0]<0.8||ranked[0]-ranked[1]<0.25)reason="Uncertain or mixed intent";
 return {label:winner,probabilities,evidence,compared_with:rival,
  decision:reason?"review":"route",review_reason:reason,
  recognized_tokens:[...words.values()].reduce((a,b)=>a+b,0)};
}
""".replace("MODEL_PLACEHOLDER", model)
    start = page.index('  const response=await fetch(')
    end = page.index('  result.replaceChildren();', start)
    page = page[:start] + '  const data=localPredict(ticket.value);\n' + page[end:]
    page = page.replace('<script>\nconst examples', '<script>\n' + inference + '\nconst examples')
    (ROOT / "demo.html").write_text(page, encoding="utf-8")
    print("Created demo.html")


if __name__ == "__main__":
    main()
