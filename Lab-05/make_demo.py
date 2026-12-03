"""Create explicitly fictional university documents and evaluation questions."""
import json
from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parent
FACTS = [
 ('library', 'The library opens at 8 AM on weekdays and closes at 8 PM. Students may borrow three books for fourteen days.',
  'How many books can students borrow and for how long?', 'Three books for fourteen days.'),
 ('registration', 'Module registration closes on 15 January. Late registration requires approval from the programme coordinator.',
  'Who approves late module registration?', 'The programme coordinator.'),
 ('assessment', 'The coursework deadline is 20 February. An extension request must be submitted at least three working days before the deadline.',
  'When must an extension request be submitted?', 'At least three working days before the deadline.'),
 ('computing', 'CS201 Data Structures requires CS101 Programming Fundamentals. The Computing Department offers CS101 and CS201.',
  'What is the prerequisite for CS201?', 'CS101 Programming Fundamentals.'),
 ('finance', 'Semester fees must be paid by 10 January. Students can request an instalment plan from the Finance Office.',
  'Where can a student request a fee instalment plan?', 'The Finance Office.'),
 ('support', 'IT helpdesk hours are 9 AM to 5 PM on weekdays. Report password issues to helpdesk@demo.example.',
  'Where should password issues be reported?', 'helpdesk@demo.example.'),
 ('transport', 'The campus shuttle leaves the main gate at 5 PM. Students must show a valid student ID to board.',
  'What is required to board the shuttle?', 'A valid student ID.'),
 ('labs', 'Lab B204 contains twenty computers. Food and drinks are not allowed inside B204.',
  'How many computers are in B204?', 'Twenty computers.')]

def main():
    directory = ROOT / 'documents'
    directory.mkdir(exist_ok=True)
    evaluation = []
    for name, facts, question, answer in FACTS:
        filename = name + '.pdf'
        with pymupdf.open() as pdf:
            page = pdf.new_page()
            page.insert_text((50, 60), 'FICTIONAL UNIVERSITY - TEACHING FIXTURE', fontsize=12)
            page.insert_textbox(pymupdf.Rect(50, 100, 540, 740), facts, fontsize=12)
            pdf.save(directory / filename)
        evaluation.append({'question': question, 'reference_answer': answer, 'supporting_documents': [filename]})
    evaluation.append({'question': 'What time does the library close and the campus shuttle leave?', 'reference_answer': 'The library closes at 8 PM on weekdays and the shuttle leaves at 5 PM.', 'supporting_documents': ['library.pdf', 'transport.pdf']})
    evaluation.append({'question': 'What is the university vice chancellor salary?', 'reference_answer': 'I do not know from these documents.', 'supporting_documents': []})
    (ROOT / 'evaluation.json').write_text(json.dumps(evaluation, indent=2))
    print('Created eight fictional PDFs and ten evaluation questions.')

if __name__ == '__main__':
    main()
