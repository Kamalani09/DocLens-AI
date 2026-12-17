from pathlib import Path
from core import Part
import pymupdf as pdf
def handbook():
    pages=[
      ['Staff travel policy','Employees must submit reimbursement claims within 21 days of returning.',
       'Rail journeys longer than four hours qualify for a sleeper berth.',
       'The finance director approves international travel.'],
      ['Customer service','Merchandise may be returned within 45 days of delivery.',
       'A receipt is required for refunds.','The repair centre is closed on Sundays.'],
      ['Warehouse operations','Replacement shipments depart on Wednesdays.',
       'Each carton holds 18 bottles.','The minimum order is 36 bottles.']]
    d=pdf.open()
    for lines in pages:
        p=d.new_page()
        for i,line in enumerate(lines):
            p.insert_text((40,55+i*36),line,fontsize=12 if i else 17)
    return d.tobytes()

# Freeze questions and expected source pages before running candidate retrieval.
cases=[
('How long do staff have to file a travel expense claim?', '21 days',1),
('Who authorizes overseas trips?', 'finance director',1),
('When can I get a sleeping berth on the train?', 'four hours',1),
('How much time do buyers have to send goods back?', '45 days',2),
('What proof of purchase do I need for a refund?', 'receipt',2),
('Which day is the repair shop shut?', 'sundays',2),
('When are replacements shipped?', 'wednesdays',3),
('How many bottles fit in one box?', '18 bottles',3),
('What is the smallest order I can place?', '36 bottles',3),
('What is the maximum hotel allowance?', None,None),
('Who manages the repair centre?', None,None),
('How much does shipping cost?', None,None)]

