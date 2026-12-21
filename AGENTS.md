# Agents

## Workspace layout

The outer folder is a plain directory containing sibling Git repositories.

- `pytorch/` contains the upstream checkout. Run source Git commands, review diffs and make upstream changes there. Read the checkout’s applicable `AGENTS.md` and `CONTRIBUTING.md` files first.
- `workspace/` owns the dev container configuration, editor settings, setup scripts, notes and local experiments. Keep experiments here unless explicitly asked to move them upstream.

`workspace/setup.sh` manages links from the outer folder to files in `workspace/`. Keep the repositories side by side. Do not nest the source checkout inside `workspace/` or add it as a submodule.

## README.md

Read the README for setup, commands and checks. Keep a development README short and focused on how to work with the project. Use examples that work across agents and models. Prefer short lists over long tables. Keep session notes and implementation details out.

Apply these README rules to `workspace/README.md`. Keep issue-specific commands and investigation notes in the corresponding issue directory.

### Work overview

Place **Work overview** after the introduction and before setup or commands. List **Open pull requests**, **Actioned pull requests**, **Open issues** and **Closed issues** in that order. Omit empty subsections and omit the overview when empty. Keep linked entries brief, connect pull requests to issues, verify status before moving entries and preserve history.

### Common commands

Keep a copyable **Common commands** section in workflow order. Cover preparation and activation, builds and rebuilds, running, tests and checks, then benchmarks where relevant. Introduce each block with a short description, including prerequisites and timing when useful. Use headings only for groups of commands. Update the section when general workflows change, including commands moved out of container setup.

## Temporary files

- Use the system `/tmp` for disposable examples, logs, screenshots and scratch work. Clean up your own files. Prefer showing changes through the Git diff.
- The repository’s `tmp/` belongs to the user. Leave existing files and directories untouched unless asked. Only add requested artifacts or uncommitted inputs that must survive a reboot.

## Runnable scripts

Give each standalone script an appropriate shebang (for example, `#!/usr/bin/env python` for Python) and set its executable bit with `chmod +x`. Show the direct invocation, such as `./script.py`. If the script needs a virtual environment, include activation in the once-per-shell setup.

## Presenting commands to the user

Separate setup (working directory, environment activation, persistent exports) from repeatable work in separately labeled code blocks. Distinguish once-per-environment preparation from once-per-shell setup. Omit setup already satisfied. Keep command-specific environment assignments with the work command.

Put descriptions, prerequisites, and explanations outside code blocks. Snippets should contain only commands, without comments, so the copy button copies exactly what the user should run. Repeating work with shell history should not repeat setup.

## Missing tools

If a required command is missing, use a workaround to complete the task. Afterwards, tell the user which tool was missing and why it was needed so they can add it to `.devcontainer/`.

## Markdown formatting

Match the file’s paragraph wrapping. If it uses one physical line per paragraph, keep that style even when a paragraph exceeds the code line-length limit. For new files, follow the closest comparable Markdown file.

## User questions

When the user asks a question, answer it. Make changes only if the user also asks for them. This includes questions about earlier decisions and reports of potential problems.
