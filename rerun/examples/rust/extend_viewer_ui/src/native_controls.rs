//! Native simulator controls, ported from RobotSim Studio API contracts.
use rerun::external::egui;
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    sync::mpsc::{self, Receiver},
    time::{Duration, Instant},
};

fn request(path: &str, body: Option<Value>) -> Result<Value, String> {
    // A digital-twin gateway can route explicit joint commands to hardware.
    // Reuse connections instead of starting a curl process per sample.
    static AGENT: std::sync::OnceLock<ureq::Agent> = std::sync::OnceLock::new();
    let agent = AGENT.get_or_init(|| {
        ureq::Agent::new_with_config(
            ureq::config::Config::builder()
                .timeout_connect(Some(Duration::from_millis(300)))
                .timeout_global(Some(Duration::from_secs(2)))
                .proxy(None)
                .build(),
        )
    });
    let base = std::env::var("CLANKA_API_URL").unwrap_or_else(|_| "http://127.0.0.1:8001".into());
    let url = format!("{}/api/v1/{path}", base.trim_end_matches('/'));
    let response = match body {
        Some(body) => agent.post(&url).send_json(body),
        None => agent.get(&url).call(),
    };
    response
        .map_err(|err| format!("RobotSim request failed: {err}"))?
        .into_body()
        .read_json()
        .map_err(|err| format!("Invalid RobotSim response: {err}"))
}
type Reply = Result<Value, String>;
fn worker(ctx: egui::Context, f: impl FnOnce() -> Reply + Send + 'static) -> Receiver<Reply> {
    let (tx, rx) = mpsc::sync_channel(1);
    let worker_ctx = ctx.clone();
    if let Err(err) = std::thread::Builder::new()
        .name("clanka-api".into())
        .spawn(move || {
            if tx.send(f()).is_ok() {
                worker_ctx.request_repaint();
            }
        })
    {
        rerun::external::re_log::error!("Could not start RobotSim request worker: {err}");
        ctx.request_repaint();
    }
    rx
}
fn take(rx: &mut Option<Receiver<Reply>>) -> Option<Reply> {
    let r = match rx.as_ref()?.try_recv() {
        Ok(r) => r,
        Err(mpsc::TryRecvError::Empty) => return None,
        Err(mpsc::TryRecvError::Disconnected) => Err("Worker disconnected".into()),
    };
    *rx = None;
    Some(r)
}
fn show_json(ui: &mut egui::Ui, value: &Value) {
    let mut text = serde_json::to_string_pretty(value).unwrap_or_default();
    ui.add(
        egui::TextEdit::multiline(&mut text)
            .desired_width(f32::INFINITY)
            .interactive(false)
            .code_editor(),
    );
}
const JOINTS: [(&str, f64, f64); 7] = [
    ("s0", -1.702, 1.702),
    ("s1", -2.147, 1.047),
    ("e0", -3.054, 3.054),
    ("e1", -0.05, 2.618),
    ("w0", -3.059, 3.059),
    ("w1", -1.571, 2.094),
    ("w2", -3.059, 3.059),
];

pub struct RobotControls {
    state: Value,
    sim: Value,
    meta: Value,
    capabilities: Value,
    poll: Option<Receiver<Reply>>,
    sim_poll: Option<Receiver<Reply>>,
    ctx: egui::Context,
    last_sim_poll: Instant,
    command: Option<Receiver<Reply>>,
    command_kind: String,
    last_poll: Instant,
    last_good: Option<Instant>,
    poll_error: String,
    status: String,
    tab: usize,
    right: bool,
    speed: f64,
    steps: i32,
    mode: String,
    body: String,
    reference: String,
    target: [f64; 3],
    quat: [f64; 4],
    options: Value,
    result: Value,
    solution: Option<(Value, BTreeMap<String, f64>)>,
    seed: BTreeMap<String, f64>,
    pending_joints: BTreeMap<String, f64>,
    joint_targets: BTreeMap<String, f64>,
    live: bool,
    last_send: Instant,
    viewport_drag: bool,
    drag_solution: Option<Value>,
    drag_last_target: Option<[f32; 3]>,
    drag_arm: bool,
}
impl Default for RobotControls {
    fn default() -> Self {
        Self {
            state: Value::Null,
            sim: Value::Null,
            meta: Value::Null,
            capabilities: Value::Null,
            poll: None,
            sim_poll: None,
            ctx: egui::Context::default(),
            last_sim_poll: Instant::now() - Duration::from_secs(1),
            command: None,
            command_kind: String::new(),
            last_poll: Instant::now() - Duration::from_secs(1),
            last_good: None,
            poll_error: "Connecting".into(),
            status: "Ready".into(),
            tab: 0,
            right: false,
            speed: 1.,
            steps: 1,
            mode: "realtime".into(),
            body: String::new(),
            reference: String::new(),
            target: [0.; 3],
            quat: [0., 0., 0., 1.],
            options: json!({"mode":"position","max_iterations":100,"damping":0.01,"position_tolerance":0.001,"orientation_tolerance":0.01,"position_weight":1.0,"orientation_weight":1.0,"max_joint_step":0.2,"minimum_step":0.000001,"max_backtracking_steps":10}),
            result: Value::Null,
            solution: None,
            seed: BTreeMap::new(),
            pending_joints: BTreeMap::new(),
            joint_targets: BTreeMap::new(),
            live: false,
            last_send: Instant::now(),
            viewport_drag: false,
            drag_solution: None,
            drag_last_target: None,
            drag_arm: false,
        }
    }
}
impl RobotControls {
    pub fn is_live_control(&self) -> bool {
        self.fresh() && (self.live || (self.viewport_drag && self.tab == 2))
    }

    fn queue_joint_target(&mut self, name: String, value: f64) {
        self.joint_targets.insert(name.clone(), value);
        self.pending_joints.insert(name, value);
    }

    fn joint_target(&self, name: &str, actual: f64) -> f64 {
        self.joint_targets.get(name).copied().unwrap_or(actual)
    }

    fn clear_joint_targets(&mut self) {
        self.pending_joints.clear();
        self.joint_targets.clear();
    }

    fn fresh(&self) -> bool {
        self.last_good
            .is_some_and(|t| t.elapsed() < Duration::from_secs(2))
            && self.poll_error.is_empty()
    }
    fn send(&mut self, path: &str, body: Option<Value>, kind: &str) {
        if self.command.is_some() {
            return;
        }
        self.solution = None;
        let path = path.to_owned();
        self.command_kind = kind.to_owned();
        self.status = format!("Running {kind}…");
        self.command = Some(worker(self.ctx.clone(), move || request(&path, body)));
    }
    fn arm(&self) -> &'static str {
        if self.right { "right" } else { "left" }
    }
    fn current_seed(&self) -> BTreeMap<String, f64> {
        JOINTS
            .iter()
            .filter_map(|(j, _, _)| {
                let name = format!("{}_{j}", self.arm());
                self.state["joints"][&name]["position"]
                    .as_f64()
                    .map(|v| (name, v))
            })
            .collect()
    }
    fn update(&mut self, ui: &egui::Ui) {
        self.ctx = ui.ctx().clone();
        if let Some(r) = take(&mut self.poll) {
            match r {
                Ok(v) => {
                    self.state = v["state"].clone();
                    self.last_good = Some(Instant::now());
                    self.poll_error.clear();
                }
                Err(e) => {
                    self.poll_error = e;
                    self.clear_joint_targets();
                    self.live = false;
                }
            }
        }
        if self.poll.is_none() && self.last_poll.elapsed() >= Duration::from_millis(33) {
            self.last_poll = Instant::now();
            self.poll = Some(worker(self.ctx.clone(), || {
                request("robots/baxter/state", None)
            }));
        }
        if let Some(reply) = take(&mut self.sim_poll) {
            match reply {
                Ok(value) => self.sim = value,
                Err(err) => self.status = err,
            }
        }
        if self.sim_poll.is_none()
            && matches!(self.tab, 0 | 3)
            && self.last_sim_poll.elapsed() >= Duration::from_millis(500)
        {
            self.last_sim_poll = Instant::now();
            self.sim_poll = Some(worker(self.ctx.clone(), || request("simulation", None)));
        }
        if let Some(r) = take(&mut self.command) {
            match r {
                Ok(v) => {
                    self.status = format!("{}: response received", self.command_kind);
                    match self.command_kind.as_str() {
                        "metadata" => {
                            self.solution = None;
                            self.meta = v["robot"].clone();
                            self.capabilities = v["kinematics"].clone();
                            if let Some(o) = self
                                .capabilities
                                .pointer("/inverse_kinematics/default_options")
                                .filter(|o| o.is_object())
                            {
                                self.options = o.clone();
                            }
                        }
                        "Drag IK" => {
                            self.drag_solution = if v["success"].as_bool() == Some(true) {
                                Some(v["joint_positions"].clone())
                            } else {
                                None
                            };
                            self.result = v;
                        }
                        "IK" => {
                            if v["success"].as_bool() == Some(true)
                                && v["joint_positions"].is_object()
                            {
                                self.solution =
                                    Some((v["joint_positions"].clone(), self.seed.clone()));
                            } else {
                                self.solution = None;
                                self.status = "IK did not converge; no motion sent".into();
                            }
                            self.result = v;
                        }
                        _ => self.result = v,
                    }
                }
                Err(e) => {
                    self.status = e;
                    self.clear_joint_targets();
                    self.live = false;
                    self.solution = None;
                }
            }
        }
        if self.fresh()
            && self.live
            && self.command.is_none()
            && !self.pending_joints.is_empty()
            && self.last_send.elapsed() >= Duration::from_millis(33)
        {
            let positions = std::mem::take(&mut self.pending_joints);
            self.last_send = Instant::now();
            self.send(
                "robots/baxter/joints",
                Some(json!({"positions":positions})),
                "Joint motion",
            );
        }
        ui.ctx()
            .request_repaint_after(Duration::from_millis(if self.live || self.viewport_drag {
                16
            } else {
                50
            }));
    }
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        if std::env::var_os("CLANKA_DIGITAL_TWIN").is_some() {
            ui.colored_label(
                egui::Color32::YELLOW,
                "BAXTER DIGITAL TWIN — hardware gateway connected",
            );
            ui.label("Follow mode blocks motion. Drive mode can move physical arms.");
        }
        self.update(ui);
        if std::env::var_os("CLANKA_DIGITAL_TWIN").is_none() {
            ui.strong("Local RobotSim • simulator only");
        }
        ui.label(if self.fresh() {
            "Live feedback"
        } else {
            "Feedback unavailable / stale"
        });
        if !self.poll_error.is_empty() {
            ui.label(&self.poll_error);
        }
        let old_tab = self.tab;
        ui.horizontal_wrapped(|ui| {
            for (i, t) in ["Simulation", "Joints", "Cartesian", "Diagnostics"]
                .iter()
                .enumerate()
            {
                ui.selectable_value(&mut self.tab, i, *t);
            }
        });
        if old_tab != self.tab {
            self.live = false;
            self.clear_joint_targets();
            self.solution = None;
        }
        let idle = self.command.is_none();
        let fresh = self.fresh();
        match self.tab {
            0 => {
                ui.label(format!(
                    "Status: {} | Mode: {}",
                    self.sim["status"], self.sim["mode"]
                ));
                ui.add_enabled_ui(idle, |ui| {
                    ui.horizontal_wrapped(|ui| {
                        for a in ["start", "pause", "resume", "reset", "stop"] {
                            if ui.button(a).clicked() {
                                self.clear_joint_targets();
                                self.solution = None;
                                self.send(&format!("simulation/{a}"), Some(json!({})), a);
                            }
                        }
                    });
                    ui.add(egui::Slider::new(&mut self.speed, 0.1..=5.).text("Speed factor"));
                    if ui.button("Set speed").clicked() {
                        self.send(
                            "simulation/speed",
                            Some(json!({"factor":self.speed})),
                            "Speed",
                        );
                    }
                    ui.horizontal_wrapped(|ui| {
                        for m in ["realtime", "accelerated", "fixed_step"] {
                            ui.selectable_value(&mut self.mode, m.into(), m);
                        }
                    });
                    if ui.button("Set mode").clicked() {
                        self.send("simulation/mode", Some(json!({"mode":self.mode})), "Mode");
                    }
                    ui.add(egui::Slider::new(&mut self.steps, 1..=100).text("Steps"));
                    if ui.button("Step simulation").clicked() {
                        self.send("simulation/step", Some(json!({"steps":self.steps})), "Step");
                    }
                });
                ui.collapsing("Physics statistics", |ui| {
                    show_json(ui, &self.sim["statistics"])
                });
            }
            1 => {
                let old_arm = self.right;
                ui.horizontal(|ui| {
                    ui.selectable_value(&mut self.right, false, "Left");
                    ui.selectable_value(&mut self.right, true, "Right");
                });
                if old_arm != self.right {
                    self.clear_joint_targets();
                    self.live = false;
                }
                ui.add_enabled_ui(fresh, |ui| {
                    if ui
                        .checkbox(&mut self.live, "Enable live slider motion")
                        .changed()
                    {
                        self.clear_joint_targets();
                    }
                });
                if !self.live || !fresh {
                    self.clear_joint_targets();
                }
                let arm = self.arm();
                for (j, min, max) in JOINTS
                    .into_iter()
                    .chain(std::iter::once(("head_pan", -1.396, 1.396)))
                {
                    let name = if j == "head_pan" {
                        j.to_owned()
                    } else {
                        format!("{arm}_{j}")
                    };
                    if let Some(actual) = self.state["joints"][&name]["position"].as_f64() {
                        let mut value = self.joint_target(&name, actual);
                        ui.label(format!("{name}: {actual:.3} rad"));
                        let response = ui.add_enabled(
                            fresh && self.live,
                            egui::Slider::new(&mut value, min..=max).suffix(" rad"),
                        );
                        if response.changed() {
                            self.queue_joint_target(name, value);
                            self.solution = None;
                        }
                    }
                }
                ui.add_enabled_ui(fresh&&idle,|ui|{for (label,opening) in [("Open gripper",1.0),("Close gripper",0.0)] {if ui.button(label).clicked(){self.clear_joint_targets();self.send("robots/baxter/interface/command",Some(json!({"operation":"gripper","end_effector":format!("{arm}_hand"),"opening":opening})),label);}}});
            }
            2 => {
                ui.add_enabled_ui(idle, |ui| {
                ui.label("Numerical Cartesian target (not viewport dragging)");
                let mut changed=false;
                ui.horizontal(|ui|{changed|=ui.selectable_value(&mut self.right,false,"Left").changed();changed|=ui.selectable_value(&mut self.right,true,"Right").changed();});
                let names:Vec<String>=self.state["bodies"].as_object().map(|m|m.keys().cloned().collect()).unwrap_or_default();
                egui::ComboBox::from_id_salt("clanka_body").selected_text(if self.body.is_empty(){"Select body"}else{&self.body}).show_ui(ui,|ui|{for n in &names {changed|=ui.selectable_value(&mut self.body,n.clone(),n).changed();}});
                egui::ComboBox::from_id_salt("clanka_ref").selected_text(if self.reference.is_empty(){"World"}else{&self.reference}).show_ui(ui,|ui|{changed|=ui.selectable_value(&mut self.reference,String::new(),"World").changed();for n in &names{changed|=ui.selectable_value(&mut self.reference,n.clone(),n).changed();}});
                let reference=if self.reference.is_empty(){Value::Null}else{json!(self.reference)};
                if ui.add_enabled(fresh&&idle&&!self.body.is_empty(),egui::Button::new("Read current FK")).clicked(){self.send("robots/baxter/kinematics/fk",Some(json!({"body":self.body,"reference_body":reference})),"FK");}
                if self.command_kind=="FK" && self.result["pose"].is_object() && ui.button("Copy FK pose to target").clicked(){for i in 0..3 {if let Some(v)=self.result["pose"]["position"][i].as_f64(){self.target[i]=v;}}for i in 0..4{if let Some(v)=self.result["pose"]["orientation"][i].as_f64(){self.quat[i]=v;}}changed=true;}
                for (i,l) in ["X","Y","Z"].iter().enumerate(){ui.horizontal(|ui|{ui.label(*l);changed|=ui.add(egui::DragValue::new(&mut self.target[i]).speed(0.005).suffix(" m")).changed();});}
                ui.label("Quaternion (x, y, z, w)"); for i in 0..4{changed|=ui.add(egui::DragValue::new(&mut self.quat[i]).speed(0.005)).changed();}
                ui.collapsing("IK solver settings",|ui|{
                    let mut mode=self.options["mode"].as_str().unwrap_or("position").to_owned();
                    ui.horizontal_wrapped(|ui|{for m in ["position","orientation","pose"]{changed|=ui.selectable_value(&mut mode,m.to_owned(),m).changed();}}); self.options["mode"]=json!(mode);
                    for key in ["max_iterations","max_backtracking_steps"]{let mut v=self.options[key].as_i64().unwrap_or(10);ui.horizontal(|ui|{ui.label(key);if ui.add(egui::DragValue::new(&mut v).range(1..=if key=="max_iterations"{1000}else{32})).changed(){self.options[key]=json!(v);changed=true;}});}
                    for key in ["damping","position_tolerance","orientation_tolerance","position_weight","orientation_weight","max_joint_step","minimum_step"]{let mut v=self.options[key].as_f64().unwrap_or(0.01);ui.horizontal(|ui|{ui.label(key);if ui.add(egui::DragValue::new(&mut v).speed(0.0001).range(0.00000001..=100.)).changed(){self.options[key]=json!(v);changed=true;}});}
                });
                if changed{self.solution=None;}
                let seed=self.current_seed(); let joints:Vec<String>=seed.keys().cloned().collect();
                let valid=fresh&&idle&&seed.len()==7&&!self.body.is_empty()&&self.body!=self.reference&&self.target.iter().all(|v|v.is_finite())&&self.quat.iter().all(|v|v.is_finite());
                ui.add_enabled_ui(valid,|ui|{
                    if ui.button("Solve IK (no motion)").clicked(){let norm=self.quat.iter().map(|v|v*v).sum::<f64>().sqrt();if norm>1e-9{let q=self.quat.map(|v|v/norm);self.seed=seed.clone();self.solution=None;self.send("robots/baxter/kinematics/ik",Some(json!({"body":self.body,"reference_body":reference,"target":{"position":self.target,"orientation":q},"joint_names":joints,"initial_positions":seed,"options":self.options})),"IK");}else{self.status="Invalid zero quaternion".into();}}
                    if ui.button("Calculate Jacobian").clicked(){self.send("robots/baxter/kinematics/jacobian",Some(json!({"body":self.body,"reference_body":reference,"joint_names":joints})),"Jacobian");}
                });
                let solution=self.solution.clone().filter(|(p,s)|s.len()==7&&s.iter().all(|(k,v)|seed.get(k).is_some_and(|a|(a-v).abs()<0.01))&&p.as_object().is_some_and(|m|!m.is_empty()&&m.iter().all(|(k,v)|s.contains_key(k)&&v.as_f64().is_some_and(|n|n.is_finite()))));
                if ui.add_enabled(valid&&solution.is_some(),egui::Button::new("Apply converged IK solution")).clicked(){if let Some((p,_))=solution{self.clear_joint_targets();self.solution=None;self.send("robots/baxter/joints",Some(json!({"positions":p})),"IK motion");}}
                ui.small("Apply requires convergence and unchanged seed (<0.01 rad). Collision-aware planning is not provided.");
                ui.collapsing("FK / IK / Jacobian result",|ui|show_json(ui,&self.result));
                });
            }
            _ => {
                if ui
                    .add_enabled(
                        idle,
                        egui::Button::new("Fetch robot metadata and capabilities"),
                    )
                    .clicked()
                {
                    self.command_kind = "metadata".into();
                    self.command = Some(worker(self.ctx.clone(), || {
                        Ok(
                            json!({"robot":request("robots/baxter",None)?,"kinematics":request("robots/baxter/kinematics",None)?}),
                        )
                    }));
                }
                for (label, value) in [
                    ("Robot metadata", &self.meta),
                    ("Kinematics capabilities", &self.capabilities),
                    ("Live state", &self.state),
                    ("Simulation", &self.sim),
                ] {
                    ui.collapsing(label, |ui| show_json(ui, value));
                }
            }
        }
        ui.separator();
        ui.checkbox(
            &mut self.viewport_drag,
            "Enable viewport translation (drag arrows)",
        );
        let body = format!("{}_gripper_tcp", self.arm());
        let pose = &self.state["bodies"][&body]["position"];
        let xyz = (|| {
            Some([
                pose[0].as_f64()? as f32,
                pose[1].as_f64()? as f32,
                pose[2].as_f64()? as f32,
            ])
        })();
        let pose_id = egui::Id::unique("clanka_drag_pose");
        let target_id = egui::Id::unique("clanka_drag_target");
        let enabled = self.viewport_drag && fresh && self.tab == 2 && xyz.is_some();
        ui.ctx().data_mut(|d| {
            if enabled {
                if let Some(xyz) = xyz {
                    d.insert_temp(pose_id, xyz);
                }
            } else {
                d.remove::<[f32; 3]>(pose_id);
                d.remove::<[f32; 3]>(target_id);
            }
        });
        if !enabled || self.drag_arm != self.right {
            self.drag_last_target = None;
            self.drag_arm = self.right;
            ui.ctx().data_mut(|d| d.remove::<[f32; 3]>(target_id));
        }
        let target = ui.ctx().data(|d| d.get_temp::<[f32; 3]>(target_id));
        if enabled
            && self.command.is_none()
            && self.last_send.elapsed() >= Duration::from_millis(50)
        {
            let seed = self.current_seed();
            if let Some(target) = target
                .filter(|t| t.iter().all(|v| v.is_finite()) && Some(*t) != self.drag_last_target)
            {
                if seed.len() == 7 {
                    self.last_send = Instant::now();
                    self.drag_last_target = Some(target);
                    let joints: Vec<String> = seed.keys().cloned().collect();
                    let mut options = self.options.clone();
                    options["mode"] = json!("position");
                    self.command_kind = "Drag motion".into();
                    self.command = Some(worker(self.ctx.clone(), move || {
                        let v = request(
                            "robots/baxter/kinematics/ik",
                            Some(
                                json!({"body":body,"reference_body":null,"target":{"position":target,"orientation":[0,0,0,1]},"joint_names":joints,"initial_positions":seed,"options":options}),
                            ),
                        )?;
                        if v["success"].as_bool() != Some(true) {
                            return Err("Drag IK did not converge".into());
                        }
                        let p = &v["joint_positions"];
                        if !p.as_object().is_some_and(|m| {
                            m.len() == 7
                                && m.iter().all(|(k, v)| {
                                    seed.contains_key(k)
                                        && v.as_f64().is_some_and(|n| {
                                            n.is_finite() && (n - seed[k]).abs() <= 0.25
                                        })
                                })
                        }) {
                            return Err("Drag joint step rejected".into());
                        }
                        request("robots/baxter/joints", Some(json!({"positions":p})))
                    }));
                }
            }
        }
        ui.small("Drag an axis without Shift. Disable viewport translation to reset target. Simulator only; no collision planning.");
        if enabled {
            ui.ctx().request_repaint_after(Duration::from_millis(16));
        }
        if ui
            .add_enabled(idle && fresh, egui::Button::new("Hold position"))
            .clicked()
        {
            self.live = false;
            self.clear_joint_targets();
            self.solution = None;
            self.send("robots/baxter/hold", Some(json!({})), "Hold");
        }
        ui.label(&self.status);
    }
}

#[cfg(test)]
mod tests {
    use super::RobotControls;

    #[test]
    fn slider_does_not_snap_back_to_stale_feedback_after_dispatch() {
        let mut controls = RobotControls::default();
        controls.queue_joint_target("left_s0".into(), 0.5);
        let sent = std::mem::take(&mut controls.pending_joints);
        assert_eq!(sent.get("left_s0"), Some(&0.5));
        assert_eq!(controls.joint_target("left_s0", 0.1), 0.5);
        controls.clear_joint_targets();
        assert_eq!(controls.joint_target("left_s0", 0.1), 0.1);
    }

    #[test]
    fn unsent_motion_is_coalesced_to_the_latest_target() {
        let mut controls = RobotControls::default();
        for step in 0..1000 {
            controls.queue_joint_target("left_s0".into(), f64::from(step) / 1000.0);
        }
        assert_eq!(controls.pending_joints.len(), 1);
        assert_eq!(controls.pending_joints.get("left_s0"), Some(&0.999));
    }
}
