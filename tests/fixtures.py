"""A small fake Prüfungsordnung that has the same problems as the real ones:
title page, table of contents, header and footer on every page, hyphenated words,
"§" references at the start of wrapped lines, sections spanning two pages, and an appendix.
"""

from pathlib import Path

PAGES = [
    # page 1: title + table of contents
    """Amtliche Bekanntmachungen der Hochschule Mittweida Nr. 7/2024
Prüfungsordnung für den Bachelorstudiengang Angewandte Mathematik
an der Hochschule Mittweida vom 1. März 2024
Aufgrund von § 13 Abs. 4 des Sächsischen Hochschulgesetzes hat der Fakultätsrat die
folgende Prüfungsordnung beschlossen. Sie regelt Ablauf, Organisation und Bewertung
der Prüfungen im Bachelorstudiengang Angewandte Mathematik und gilt für alle Studierenden.
Inhaltsverzeichnis
§ 1 Geltungsbereich
§ 2 Regelstudienzeit
§ 3 Prüfungsausschuss
§ 4 Wiederholung von Prüfungsleistungen
Anlage 1 Studienablaufplan
Seite 1 von 3""",
    # page 2
    """Amtliche Bekanntmachungen der Hochschule Mittweida Nr. 7/2024
§ 1 Geltungsbereich
Diese Prüfungsordnung gilt für Studierende des Bachelorstudiengangs Angewandte Mathe-
matik, die ihr Studium ab dem Wintersemester 2024/25 aufnehmen.
§ 2 Regelstudienzeit
(1) Die Regelstudienzeit beträgt sieben Semester einschließlich der Bachelorarbeit.
(2) Der Studienumfang beträgt 210 Leistungspunkte (ECTS). Näheres regelt
§ 4 Abs. 2 gilt entsprechend für Teilzeitstudierende.
§ 3
Prüfungsausschuss
(1) Für die Organisation der Prüfungen wird ein Prüfungsausschuss gebildet.
(2) Der Prüfungsausschuss achtet darauf, dass die Bestimmungen dieser Prüfungs-
ordnung eingehalten werden. Er berichtet regelmäßig der Fakultät.
Seite 2 von 3""",
    # page 3
    """Amtliche Bekanntmachungen der Hochschule Mittweida Nr. 7/2024
(3) Die Mitglieder des Prüfungsausschusses unterliegen der Amtsverschwiegenheit.
§ 4 Wiederholung von Prüfungsleistungen
(1) Nicht bestandene Modulprüfungen können zweimal wiederholt werden.
(2) Die erste Wiederholungsprüfung muss innerhalb eines Jahres nach dem
ersten Versuch abgelegt werden. Eine Wiederholung bestandener Prüfungen ist nicht zulässig.
Anlage 1 Studienablaufplan
Im ersten Semester werden Analysis I, Lineare Algebra I und Programmierung belegt.
Seite 3 von 3""",
]


def write_fake_pdf(path: Path) -> Path:
    import pymupdf

    doc = pymupdf.open()
    for text in PAGES:
        page = doc.new_page()
        page.insert_text((50, 60), text, fontsize=9)
    doc.save(path)
    doc.close()
    return path
