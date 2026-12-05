//! This example shows how to wrap the Rerun Viewer in your own GUI.

use rerun::external::{
    arrow, eframe, egui, re_build_info, re_chunk_store, re_crash_handler, re_entity_db,
    re_grpc_server, re_log, re_log_types, re_memory, re_sdk_types, re_viewer, tokio,
};

// By using `re_memory::AccountingAllocator` Rerun can keep track of exactly how much memory it is using,
// and prune the data store when it goes above a certain limit.
// By using `mimalloc` we get faster allocations.
#[global_allocator]
static GLOBAL: re_memory::AccountingAllocator<mimalloc::MiMalloc> =
    re_memory::AccountingAllocator::new(mimalloc::MiMalloc);

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let main_thread_token = re_viewer::MainThreadToken::i_promise_i_am_on_the_main_thread();

    // Direct calls using the `log` crate to stderr. Control with `RUST_LOG=debug` etc.
    re_log::setup_logging();

    // Install handlers for panics and crashes that prints to stderr and send
    // them to Rerun analytics (if the `analytics` feature of `rerun` is on).
    re_crash_handler::install_crash_handlers(re_build_info::build_info!());

    // Listen for gRPC connections from Rerun's logging SDKs.
    // There are other ways of "feeding" the viewer though - all you need is a `re_log_channel::LogReceiver`.
    let (rx, _grpc_server_handle) = re_grpc_server::spawn_with_recv(
        re_grpc_server::ServerListener::bind("127.0.0.1:9877".parse()?)?,
        Default::default(),
        re_grpc_server::shutdown::never(),
    );

    let mut native_options = re_viewer::native::eframe_options(None);
    native_options.viewport = native_options
        .viewport
        .with_app_id("clanka_native_studio");

    let startup_options = re_viewer::StartupOptions::default();

    // This is used for analytics, if the `analytics` feature of `rerun` is on
    let app_env = re_viewer::AppEnvironment::Custom("My Wrapper".to_owned());

    let window_title = "Clanka Native Studio";
    eframe::run_native(
        window_title,
        native_options,
        Box::new(move |cc| {
            re_viewer::customize_eframe_and_setup_renderer(cc)?;

            let mut rerun_app = re_viewer::App::new(
                main_thread_token,
                re_build_info::build_info!(),
                app_env,
                startup_options,
                cc,
                None,
                re_viewer::AsyncRuntimeHandle::from_current_tokio_runtime_or_wasmbindgen()?,
            );
            rerun_app.add_log_receiver(rx);
            Ok(Box::new(MyApp {
        rerun_app,
        controls: RobotControls::default(),
    }))
        }),
    )?;

    Ok(())
}

struct MyApp {
    rerun_app: re_viewer::App,
    controls: RobotControls,
}

impl eframe::App for MyApp {
    fn save(&mut self, storage: &mut dyn eframe::Storage) {
        // Store viewer state on disk
        self.rerun_app.save(storage);
    }

    /// Called whenever we need repainting, which could be 60 Hz.
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        // First add our panel(s):
        egui::Panel::right("my_side_panel")
            .default_size(350.0)
            .show(ui, |ui| {
                self.ui(ui);
            });

        // Now show the Rerun Viewer in the remaining space:
        self.rerun_app.ui(ui, frame);
    }

    fn logic(&mut self, ctx: &egui::Context, frame: &mut eframe::Frame) {
        self.rerun_app.logic(ctx, frame);
    }
}

impl MyApp {
    fn ui(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.vertical_centered(|ui| {
            ui.heading("Clanka Robot Control");
        });
        ui.separator();

        egui::ScrollArea::vertical().show(ui, |ui| {
        self.controls.ui(ui);

        ui.separator();

        ui.collapsing("Rerun data inspector", |ui| {
            if let Some(entity_db) = self.rerun_app.recording_db() {
                entity_db_ui(ui, entity_db);
            } else {
                ui.label("Waiting for telemetry...");
            }
        });
    });
    }
}

/// Show the content of the log database.
fn entity_db_ui(ui: &mut egui::Ui, entity_db: &re_entity_db::EntityDb) {
    if let Some(store_info) = entity_db.store_info() {
        ui.label(format!("Application ID: {}", store_info.application_id()));
    }

    // There can be many timelines, but the `log_time` timeline is always there:
    let timeline = re_log_types::TimelineName::log_time();

    ui.separator();

    ui.strong("Entities");

    egui::ScrollArea::vertical()
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for entity_path in entity_db.sorted_entity_paths() {
                ui.collapsing(entity_path.to_string(), |ui| {
                    entity_ui(ui, entity_db, timeline, entity_path);
                });
            }
        });
}

fn entity_ui(
    ui: &mut egui::Ui,
    entity_db: &re_entity_db::EntityDb,
    timeline: re_log_types::TimelineName,
    entity_path: &re_log_types::EntityPath,
) {
    // Each entity can have many components (e.g. position, color, radius, …):
    if let Some(components) = entity_db
        .storage_engine()
        .store()
        .all_components_on_timeline_sorted(&timeline, entity_path)
    {
        for component in &components {
            ui.collapsing(component.to_string(), |ui| {
                component_ui(ui, entity_db, timeline, entity_path, *component);
            });
        }
    }
}

fn component_ui(
    ui: &mut egui::Ui,
    entity_db: &re_entity_db::EntityDb,
    timeline: re_log_types::TimelineName,
    entity_path: &re_log_types::EntityPath,
    component: re_sdk_types::ComponentIdentifier,
) {
    // You can query the data for any time point, but for now
    // just show the last value logged for each component:
    let query = re_chunk_store::LatestAtQuery::latest(timeline);

    let results = entity_db.storage_engine().cache().latest_at(
        re_chunk_store::ChunkTrackingMode::Report,
        &query,
        entity_path,
        [component],
    );

    if let Some(data) = results.component_batch_raw(component) {
        egui::ScrollArea::vertical()
            .auto_shrink([false, true])
            .show(ui, |ui| {
                // Iterate over all the instances (e.g. all the points in the point cloud):

                let num_instances = data.len();
                for i in 0..num_instances {
                    ui.label(format_arrow(&*data.slice(i, 1)));
                }
            });
    };
}

fn format_arrow(array: &dyn arrow::array::Array) -> String {
    use arrow::util::display::{ArrayFormatter, FormatOptions};

    let num_bytes = array.get_buffer_memory_size();
    if array.len() == 1 && num_bytes < 256 {
        // Print small items:
        let options = FormatOptions::default();
        if let Ok(formatter) = ArrayFormatter::try_new(array, &options) {
            return formatter.value(0).to_string();
        }
    }

    // Fallback:
    format!("{num_bytes} bytes")
}


struct RobotControls {
    api: String,
    right_arm: bool,
    angles: [[f64; 7]; 2],
    head: f64,
    status: String,
    pending: Option<std::sync::mpsc::Receiver<String>>,
}

impl Default for RobotControls {
    fn default() -> Self {
        Self {
            api: "http://127.0.0.1:8001/api/v1".to_owned(),
            right_arm: false,
            angles: [[0.0; 7]; 2],
            head: 0.0,
            status: "Ready".to_owned(),
            pending: None,
        }
    }
}

impl RobotControls {
    fn send(&mut self, path: &str, body: String) {
        if self.pending.is_some() {
            return;
        }

        let url = format!(
            "{}/{}",
            self.api.trim_end_matches('/'),
            path.trim_start_matches('/')
        );

        let (tx, rx) = std::sync::mpsc::channel();
        self.pending = Some(rx);
        self.status = "Sending command...".to_owned();

        std::thread::spawn(move || {
            let result = std::process::Command::new("curl")
                .args([
                    "-sS",
                    "--fail-with-body",
                    "--connect-timeout", "2",
                    "--max-time", "5",
                    "-X", "POST",
                    "-H", "Content-Type: application/json",
                    "-d", &body,
                    &url,
                ])
                .output();

            let message = match result {
                Ok(output) => {
                    let stdout =
                        String::from_utf8_lossy(&output.stdout);
                    let stderr =
                        String::from_utf8_lossy(&output.stderr);

                    if output.status.success() {
                        format!("Response: {stdout}")
                    } else {
                        format!("Error: {stdout} {stderr}")
                    }
                }
                Err(error) => format!("Error: {error}"),
            };

            let _ = tx.send(message);
        });
    }

    fn ui(&mut self, ui: &mut egui::Ui) {
        if let Some(rx) = &self.pending {
            match rx.try_recv() {
                Ok(message) => {
                    self.status = message;
                    self.pending = None;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    self.status = "Command worker disconnected".to_owned();
                    self.pending = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    ui.ctx().request_repaint_after(
                        std::time::Duration::from_millis(50)
                    );
                }
            }
        }

        ui.label("RobotSim API");
        ui.text_edit_singleline(&mut self.api);

        ui.separator();
        ui.label("Simulation");

        ui.add_enabled_ui(self.pending.is_none(), |ui| {
            ui.horizontal_wrapped(|ui| {
                for (label, action) in [
                    ("Start", "start"),
                    ("Pause", "pause"),
                    ("Resume", "resume"),
                    ("Reset", "reset"),
                    ("Stop", "stop"),
                ] {
                    if ui.button(label).clicked() {
                        self.send(
                            &format!("simulation/{action}"),
                            "{}".to_owned(),
                        );
                    }
                }
            });

            ui.separator();
            ui.heading("Joint control");

            ui.horizontal(|ui| {
                ui.selectable_value(
                    &mut self.right_arm, false, "Left arm"
                );
                ui.selectable_value(
                    &mut self.right_arm, true, "Right arm"
                );
            });

            let arm = if self.right_arm {
                "right"
            } else {
                "left"
            };

            let index = usize::from(self.right_arm);

            let joints = [
                ("s0", -1.702, 1.702),
                ("s1", -2.147, 1.047),
                ("e0", -3.054, 3.054),
                ("e1", -0.050, 2.618),
                ("w0", -3.059, 3.059),
                ("w1", -1.571, 2.094),
                ("w2", -3.059, 3.059),
            ];

            ui.small("Target positions in radians");

            for (i, (joint, min, max)) in
                joints.iter().enumerate()
            {
                ui.label(format!("{arm}_{joint}"));

                ui.add(
                    egui::Slider::new(
                        &mut self.angles[index][i],
                        *min..=*max
                    ).suffix(" rad")
                );

                if ui.button(format!("Apply {joint}")).clicked() {
                    let body = format!(
                        r#"{{"positions":{{"{}_{}":{}}}}}"#,
                        arm, joint, self.angles[index][i]
                    );

                    self.send("robots/baxter/joints", body);
                }
            }

            ui.separator();
            ui.heading("Head control");

            ui.add(
                egui::Slider::new(
                    &mut self.head, -1.396..=1.396
                ).suffix(" rad")
            );

            if ui.button("Apply head position").clicked() {
                self.send(
                    "robots/baxter/joints",
                    format!(
                        r#"{{"positions":{{"head_pan":{}}}}}"#,
                        self.head
                    ),
                );
            }

            ui.separator();
            ui.heading("Gripper");

            ui.horizontal(|ui| {
                for (label, opening) in [
                    ("Open", 1.0),
                    ("Close", 0.0),
                ] {
                    if ui.button(label).clicked() {
                        self.send(
                            "robots/baxter/interface/command",
                            format!(
                                r#"{{"operation":"gripper","end_effector":"{}_hand","opening":{}}}"#,
                                arm, opening
                            ),
                        );
                    }
                }
            });

            ui.separator();

            if ui.button("Hold robot position").clicked() {
                self.send(
                    "robots/baxter/hold",
                    "{}".to_owned(),
                );
            }
        });

        ui.separator();
        ui.heading("Command status");
        ui.label(&self.status);
    }
}
