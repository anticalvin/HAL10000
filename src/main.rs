use axum::{extract::State,routing::{get,post},response::Html,Json,Router};
use serde::{Serialize,Deserialize};
use std::{sync::Arc,path::PathBuf};
use tokio::sync::Mutex;
#[derive(Serialize,Deserialize,Clone,Default)]
struct Brain { ticks:u64, episodes:u64, facts:std::collections::BTreeMap<String,String>, scores:[u64;2] }
type Shared=Arc<Mutex<Brain>>;
fn path()->PathBuf {std::env::var("HAL_STATE").unwrap_or("hal-state.json".into()).into()}
async fn save(b:&Brain)->std::io::Result<()> {let p=path();let tmp=p.with_extension("tmp");tokio::fs::write(&tmp,serde_json::to_vec(b)?).await?;tokio::fs::rename(tmp,p).await}
async fn status(State(b):State<Shared>)->Json<Brain>{Json(b.lock().await.clone())}
#[derive(Deserialize)] struct Request { text:String }
async fn talk(State(b):State<Shared>,Json(q):Json<Request>)->Json<serde_json::Value>{
let b=b.lock().await;let t=q.text.trim();
let reply=if t=="status" {format!("I have completed {} ticks and {} experiments.",b.ticks,b.episodes)} else if t=="help" {"Commands: status, recall <concept>, infer <x:y pairs>, help.".into()} else if let Some(data)=t.strip_prefix("infer "){infer(data)} else if let Some(k)=t.strip_prefix("recall "){b.facts.get(k).cloned().unwrap_or("Unknown concept.".into())} else {"My native language interface currently supports status and recall. I am not a general language model.".into()};
Json(serde_json::json!({"reply":reply}))}
#[tokio::main] async fn main()->Result<(),Box<dyn std::error::Error>>{
let initial=match tokio::fs::read(path()).await {Ok(v)=>serde_json::from_slice(&v)?,Err(e) if e.kind()==std::io::ErrorKind::NotFound=>Brain::default(),Err(e)=>return Err(e.into())};
let brain=Arc::new(Mutex::new(initial));let worker=brain.clone();
tokio::spawn(async move {let mut timer=tokio::time::interval(std::time::Duration::from_secs(5));timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);loop{timer.tick().await;let mut b=worker.lock().await;b.ticks=b.ticks.saturating_add(1);let x=(b.ticks%31) as i64;let y=2*x+1;b.scores[0]+=u64::from(x==y);b.scores[1]+=u64::from(2*x+1==y);b.facts.entry("identity".into()).or_insert_with(||"HAL10000: native Rust research runtime".into());b.episodes+=1;if let Err(e)=save(&b).await{eprintln!("checkpoint failed: {e}");}}});
let app=Router::new().route("/",get(||async{Html(include_str!("../web/index.html"))})).route("/api/status",get(status)).route("/api/talk",post(talk)).with_state(brain);
let port=std::env::var("PORT").unwrap_or("8080".into());let listener=tokio::net::TcpListener::bind(format!("0.0.0.0:{port}")).await?;axum::serve(listener,app).await?;Ok(())}

fn infer(data:&str)->String {
 let pairs:Option<Vec<(i64,i64)>>=data.split_whitespace().take(33).map(|p|{let (a,b)=p.split_once(':')?;Some((a.parse().ok()?,b.parse().ok()?))}).collect();
 let Some(p)=pairs else{return "Use infer 0:1 1:3 2:5".into()};
 if p.len()<2||p.len()>32||p.iter().any(|(x,y)|x.unsigned_abs()>1000000||y.unsigned_abs()>1000000){return "Provide 2–32 bounded integer observations.".into()}
 let mut found=Vec::new();
 for a in -16i64..=16 {let b=p[0].1-a*p[0].0;if p.iter().all(|(x,y)|a*x+b==*y){found.push((a,b));}}
 match found.as_slice(){[(a,b)]=>format!("Inferred y = {a}x + {b}. Fits all observations within my affine hypothesis class."),[]=>"No affine rule in my search range fits.".into(),_=>"Ambiguous: provide more distinct inputs.".into()}
}
#[cfg(test)] mod tests {use super::*;#[test]fn affine(){assert!(infer("0:1 1:3 2:5").contains("2x + 1"));}#[test]fn ambiguous(){assert!(infer("0:1 0:1").contains("Ambiguous"));}#[test]fn invalid(){assert!(infer("bad").contains("Use infer"));}}
