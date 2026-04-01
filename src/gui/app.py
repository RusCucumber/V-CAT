from dataclasses import dataclass, field
from pathlib import Path

import flet as ft

# MEMO: 宣言的UIフレームワークにおける状態の理解が甘いため、状態になにがあるか明確にし、再設計する
# MEMO: SDD を使っても良いかも

# UI としては以下を持つ
# - 頻度リスト生成のパラメータ設定
# - 入力ファイル選択
# - 出力先フォルダ選択
# - 頻度リスト生成実行ボタン

# UI に変化をもたらす状態としては以下を持つ
# - 初期状態 (i.e., パラメータが初期値、入力ファイル・出力先フォルダが未選択)
# - パラメータ変更状態 (i.e., パラメータが変更された)
# - 入力ファイル選択状態 (i.e., 入力ファイルが選択された)
# - 出力先フォルダ選択状態 (i.e., 出力先フォルダが選択された)
# - 実行中状態 (i.e., 頻度リスト生成が実行中)
# - 実行成功状態 (i.e., 頻度リスト生成が成功)
# - エラー状態 (i.e., エラーが発生)

# 一方で、パラメータ変更状態・入力ファイル選択状態・出力先フォルダ選択状態は UI に変化をもたらさないため、

@ft.observable
@dataclass
class FrequencyListCreatorParameters:
    """
    頻度リスト生成のパラメータを管理する状態クラス
    """

    max_text_length: int = 1_000_000
    is_period_eos: bool = True
    is_excramation_eos: bool = True
    is_question_eos: bool = True
    other_eos_punctuation: str = ""
    target_verb_list: list[str] = field(default_factory=list)
    min_frequency: int = 1000
    normalization_unit: int = 1_000_000

    def set_max_text_length(self, e: ft.Event[ft.TextField]):
        try:
            self.max_text_length = int(e.control.value)
            self.display_parameters()
        except ValueError:
            print("Invalid max text length value")

    def set_is_period_eos(self, e: ft.Event[ft.Switch]):
        self.is_period_eos = e.control.value
        self.display_parameters()

    def set_is_excramation_eos(self, e: ft.Event[ft.Switch]):
        self.is_excramation_eos = e.control.value
        self.display_parameters()

    def set_is_question_eos(self, e: ft.Event[ft.Switch]):
        self.is_question_eos = e.control.value
        self.display_parameters()

    def set_other_eos_punctuation(self, e: ft.Event[ft.TextField]):
        self.other_eos_punctuation = e.control.value
        self.display_parameters()

    async def set_target_verb(self, e: ft.Event[ft.Button]):
        picked_file_path: list[ft.FilePickerFile] \
            = await ft.FilePicker().pick_files(
                allow_multiple=False,
                file_type=ft.FilePickerFileType.CUSTOM,
                allowed_extensions=[".txt"]
            )

        if len(picked_file_path) == 0:
            print("Target verbs were not selected")
            self.target_verb_list = []
            self.display_parameters()
            return

        if picked_file_path[0].path is None:
            # NOTE: file.path can be None when the app is running in the web
            print("File path is None. This app only supports desktop platforms.")
            self.target_verb_list = []
            self.display_parameters()
            return

        if not picked_file_path[0].path.endswith(".txt"):
            print("Invalid file extension. Please select a .txt file.")
            self.target_verb_list = []
            self.display_parameters()
            return

        with open(picked_file_path[0].path, "r") as f:
            self.target_verb_list = [line.strip().lower() for line in f.readlines()]

        self.display_parameters()

    def set_min_frequency(self, e: ft.Event[ft.TextField]):
        try:
            self.min_frequency = int(e.control.value)
            self.display_parameters()
        except ValueError:
            print("Invalid min frequency value")

    def set_normalization_unit(self, e: ft.Event[ft.TextField]):
        try:
            self.normalization_unit = int(e.control.value)
            self.display_parameters()
        except ValueError:
            print("Invalid normalization unit value")

    def display_parameters(self) -> None: # TODO: デバッグ用。ロギングに変更したい
        print(
            f"Max Text Length: {self.max_text_length}\n"
            f"EOS Punctuation: "
            f"{'.' if self.is_period_eos else ''} "
            f"{'!' if self.is_excramation_eos else ''} "
            f"{'?' if self.is_question_eos else ''} "
            f"{self.other_eos_punctuation}\n"
            f"Target Verb List: {self.target_verb_list}\n"
            f"Min Frequency: {self.min_frequency}\n"
            f"Normalization Unit: {self.normalization_unit}\n"
        )

@ft.observable
@dataclass
class PickedFiles:
    """
    ファイルピッカーで選択されたファイルのパスを管理する状態クラス
    """

    file_picker: ft.FilePicker | None = None
    files: list[Path] = field(default_factory=list)

    async def pick_files(self, e: ft.Event[ft.Button]):
        self.file_picker = ft.FilePicker()
        self.files = []

        picked_files: list[ft.FilePickerFile] = await self.file_picker.pick_files(allow_multiple=True)

        if len(picked_files) == 0:
            # TODO: add warning message
            print("No files were picked.")
            return

        for file in picked_files:
            if file.path is None:
                # NOTE: file.path can be None when the app is running in the web
                # TODO: add error handling
                print("File path is None. This app only supports desktop platforms.")
                continue

            self.files.append(Path(file.path))

ParameterContext = ft.create_context(FrequencyListCreatorParameters())
InputFilesContext = ft.create_context(PickedFiles())

@ft.component
def FrequencyListCreatorParametersView():
    state = ft.use_context(ParameterContext)

    return ft.Column(
        controls=[
            ft.TextField(
                label="Max Text Length",
                value=str(state.max_text_length),
                on_change=state.set_max_text_length,
            ),
            ft.Row(
                controls=[
                    ft.Switch(
                        label="Period (.) as EOS",
                        value=state.is_period_eos,
                        on_change=state.set_is_period_eos,
                    ),
                    ft.Switch(
                        label="Exclamation Mark (!) as EOS",
                        value=state.is_excramation_eos,
                        on_change=state.set_is_excramation_eos,
                    ),
                    ft.Switch(
                        label="Question Mark (?) as EOS",
                        value=state.is_question_eos,
                        on_change=state.set_is_question_eos,
                    ),
                ]
            ),
            ft.TextField(
                label="Other EOS Punctuation; separate by comma (e.g., ;, :, ...)",
                value=state.other_eos_punctuation,
                on_change=state.set_other_eos_punctuation,
            ),
            ft.Button(
                "Select a .txt File to Set a Target Verb List",
                on_click=state.set_target_verb,
            ),
            ft.TextField(
                label="Min Frequency",
                value=str(state.min_frequency),
                on_change=state.set_min_frequency,
            ),
            ft.TextField(
                label="Normalization Unit",
                value=str(state.normalization_unit),
                on_change=state.set_normalization_unit,
            ), # type: ignore
        ]
    )

@ft.component
def FilePickerButton():
    state = ft.use_context(InputFilesContext)

    return ft.Column(
        controls=[
            ft.Button("Select Files", on_click=state.pick_files),
            ft.ListView( # TODO: view を改善する; 例えば、小さいスクロール可能な領域にするなど
                expand=True,
                spacing=10,
                padding=10,
                auto_scroll=True,
                controls=[ft.Text(str(file)) for file in state.files], # type: ignore
            )
        ]
    )

@ft.component
def App():
    parameter, _ = ft.use_state(FrequencyListCreatorParameters())
    input_files, _ = ft.use_state(PickedFiles())

    parameter_setting_views = ParameterContext(
        parameter,
        lambda: FrequencyListCreatorParametersView()
    )
    file_picker_views = InputFilesContext(
        input_files,
        lambda: FilePickerButton()
    )

    return ft.Column(
        controls=[
            parameter_setting_views,
            ft.Divider(),
            file_picker_views,
        ]
    )

def main(page: ft.Page):
    page.render(App)


ft.run(main)
