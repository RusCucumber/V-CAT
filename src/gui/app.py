from dataclasses import dataclass, field
from pathlib import Path

import flet as ft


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

PickedFilesState = PickedFiles()

@ft.component
def FilePickerButton(state: PickedFiles):
    return ft.Column(
        controls=[
            ft.Button("Select Files", on_click=state.pick_files),
            ft.ListView(
                expand=True,
                spacing=10,
                padding=10,
                auto_scroll=True,
                controls=[ft.Text(str(file)) for file in state.files], # type: ignore
            )
        ]
    )

def main(page: ft.Page):
    page.render(FilePickerButton, PickedFilesState)


ft.run(main)
