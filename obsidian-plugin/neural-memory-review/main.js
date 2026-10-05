const { Notice, Plugin, PluginSettingTab, Setting } = require("obsidian");
const { execFile } = require("child_process");
const path = require("path");
const fs = require("fs");

const DEFAULT_SETTINGS = {
  pythonPath: "/usr/bin/python3",
  scriptPath: "",
  memoryRoot: "",
};

module.exports = class NeuralMemoryReviewPlugin extends Plugin {
  async onload() {
    await this.loadSettings();
    this.running = false;
    this.addSettingTab(new NeuralMemoryReviewSettingTab(this.app, this));
    this.addRibbonIcon("check-circle", this.isPrecisionMode() ? "刷新 Neural Memory V2 只读维护视图" : "Submit Neural Memory review decisions", () => {
      this.runSync(true);
    });
    this.addCommand({
      id: "sync-review-decisions",
      name: this.isPrecisionMode() ? "刷新 V2 只读维护视图（不提交审核）" : "Submit selected review decisions",
      callback: () => this.runSync(true),
    });
    this.registerMarkdownCodeBlockProcessor("neural-memory-submit", (_source, el) => {
      const button = el.createEl("button", { text: this.isPrecisionMode() ? "刷新 V2 只读维护视图" : "Submit review decisions" });
      button.addEventListener("click", () => this.runSync(true));
    });
  }

  async loadSettings() {
    this.settings = Object.assign({}, DEFAULT_SETTINGS, await this.loadData());
    const vaultRoot = this.app.vault.adapter.basePath;
    if (!this.settings.memoryRoot) this.settings.memoryRoot = vaultRoot;
    if (!this.settings.scriptPath) {
      this.settings.scriptPath = path.resolve(vaultRoot, "../app/neural_memory.py");
    }
  }

  async saveSettings() {
    await this.saveData(this.settings);
  }

  isPrecisionMode() {
    // Recheck at every click: an old open page must not submit legacy checkboxes
    // after the owner has enabled V2. Refreshing is not an AI review decision.
    return fs.existsSync(path.join(this.settings.memoryRoot, ".neural-memory", "precision", "policy.md"));
  }

  runSync(showNoChanges) {
    const precision = this.isPrecisionMode();
    if (this.running) {
      new Notice(precision ? "Neural Memory V2 维护视图正在刷新。" : "Neural Memory review submission is already running.");
      return;
    }
    this.running = true;
    const script = precision ? path.join(path.dirname(this.settings.scriptPath), "precision_adapter.py") : this.settings.scriptPath;
    const command = precision ? "compile-obsidian" : "sync-obsidian";
    execFile(
      this.settings.pythonPath,
      [script, "--root", this.settings.memoryRoot, command],
      { timeout: 30000, maxBuffer: 1024 * 1024 },
      (error, stdout, stderr) => {
        this.running = false;
        if (error) {
          new Notice(`${precision ? "Neural Memory V2 维护视图刷新失败" : "Neural Memory sync failed"}: ${stderr || error.message}`, 10000);
        } else {
          try {
            const result = JSON.parse(stdout);
            if (precision) {
              if (!result.stable_path || !result.generation) {
                throw new Error("V2 返回结果缺少维护入口或索引版本");
              }
              new Notice("V2 只读维护视图已刷新。请打开 obsidian-view/precision-v2/首页；未提交勾选，也未自动审核。", 10000);
              return;
            }
            const reviews = result.memory_reviews || {};
            const changed =
              Number(reviews.confirmed || 0) +
              Number(reviews.needs_revision || 0) +
              Number(reviews.rejected || 0) +
              Number(reviews.concepts_confirmed || 0) +
              Number(reviews.concepts_rejected || 0) +
              Number(reviews.concepts_merged || 0) +
              Number(reviews.concepts_kept_distinct || 0) +
              Number(reviews.families_confirmed || 0) +
              Number(reviews.families_rejected || 0);
            const errors = reviews.errors || [];
            if (errors.length) {
              new Notice(`Neural Memory review error: ${errors.join("; ")}`, 10000);
            } else if (changed) {
              new Notice(`Neural Memory synchronized ${changed} review decision(s).`);
            } else if (showNoChanges) {
              new Notice("Neural Memory: no new review decisions.");
            }
          } catch (parseError) {
            new Notice(`Neural Memory returned invalid output: ${parseError.message}`, 10000);
          }
        }
      }
    );
  }
};

class NeuralMemoryReviewSettingTab extends PluginSettingTab {
  constructor(app, plugin) {
    super(app, plugin);
    this.plugin = plugin;
  }

  display() {
    const { containerEl } = this;
    containerEl.empty();
    containerEl.createEl("h2", { text: "Neural Memory Review" });
    new Setting(containerEl)
      .setName("Python executable")
      .addText((text) => text
        .setValue(this.plugin.settings.pythonPath)
        .onChange(async (value) => {
          this.plugin.settings.pythonPath = value.trim();
          await this.plugin.saveSettings();
        }));
    new Setting(containerEl)
      .setName("Neural Memory script")
      .addText((text) => text
        .setValue(this.plugin.settings.scriptPath)
        .onChange(async (value) => {
          this.plugin.settings.scriptPath = value.trim();
          await this.plugin.saveSettings();
        }));
    new Setting(containerEl)
      .setName("Memory root")
      .addText((text) => text
        .setValue(this.plugin.settings.memoryRoot)
        .onChange(async (value) => {
          this.plugin.settings.memoryRoot = value.trim();
          await this.plugin.saveSettings();
        }));
  }
}
