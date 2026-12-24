// Builds the Google Form of the human study from Drive cs485_project/human_study (made by `python -m emoslider.human_study prepare`).
// Run createHumanStudyForm in Apps Script. It can be run again after a timeout: it continues the same form.
// The form is NOT published: check it, then press "Publish" in the form.
const FOLDER = ['cs485_project', 'human_study'];
const TITLE = 'Yüz fotoğrafları anketi (3 dakika)';
const INTRO = 'Merhaba! Bilkent Üniversitesi CS485 dersi projemiz için kısa bir anket: 15 soru, yaklaşık 3 dakika.\n\n' +
  '• Bütün yüzler yapay zekâ ile üretildi, gerçek kişiler değil.\n' +
  '• Doğru ya da yanlış cevap yok. Emin değilseniz ilk izleniminize göre seçin.\n' +
  '• Katılım gönüllü ve anonimdir. Ad ya da e-posta toplamıyoruz, istediğiniz an bırakabilirsiniz.\n' +
  '• Lütfen anketi yalnızca bir kez doldurun. 18 yaşından küçükseniz ya da projede çalışıyorsanız doldurmayın.';
const GROUPS = ['Ocak – Şubat', 'Mart – Nisan', 'Mayıs – Haziran', 'Temmuz – Ağustos', 'Eylül – Ekim', 'Kasım – Aralık'];

function createHumanStudyForm() {
  let folder = DriveApp.getRootFolder();
  for (const name of FOLDER) {
    const it = folder.getFoldersByName(name);
    if (!it.hasNext()) throw Error('Drive klasörü bulunamadı: ' + name);
    folder = it.next();
  }
  const versions = JSON.parse(folder.getFilesByName('form.json').next().getBlob().getDataAsString('UTF-8'));
  const images = folder.getFoldersByName('images').next();
  const props = PropertiesService.getUserProperties();
  let id = props.getProperty('human_study_form');
  const form = id ? FormApp.openById(id) : FormApp.create(TITLE, false);
  if (!id) {
    props.setProperty('human_study_form', form.getId());
    props.setProperty('human_study_done', '0');
    form.setDescription(INTRO).setCollectEmail(false).setAllowResponseEdits(false).setShowLinkToRespondAgain(false)
      .setConfirmationMessage('Teşekkürler! Cevaplarınız kaydedildi. Anketi arkadaşlarınızla paylaşırsanız çok seviniriz.');
  }
  console.log('Düzenleme bağlantısı: ' + form.getEditUrl());
  let done = Number(props.getProperty('human_study_done'));
  const flat = versions.flat();
  for (; done < flat.length; done++) {
    const q = flat[done], v = Math.floor(done / 15), n = done % 15;
    const base = v * 31 + 2 * n;  // items before this question: per version 1 page break + 15 × (image + question)
    while (form.getItems().length > base + (n ? 1 : 0)) form.deleteItem(form.getItems().length - 1);  // rest of a broken run
    if (n === 0) form.addPageBreakItem().setTitle('Sorular');
    const file = images.getFilesByName(q.code + '.jpg').next();
    form.addImageItem().setImage(file.getBlob()).setAlignment(FormApp.Alignment.CENTER).setWidth(q.choices.length === 2 ? 740 : 460);
    form.addMultipleChoiceItem().setTitle(q.code + '. ' + q.question).setChoiceValues(q.choices).setRequired(true);
    props.setProperty('human_study_done', String(done + 1));
  }
  const pages = form.getItems(FormApp.ItemType.PAGE_BREAK).map(p => p.asPageBreakItem());
  if (pages.length !== versions.length || form.getItems().length !== versions.length * 31) throw Error('Soru sayısı hatalı.');
  const first = form.addMultipleChoiceItem();
  first.setTitle('Hangi aylarda doğdunuz?').setHelpText('Yalnızca katılımcıları soru gruplarına dağıtmak için soruyoruz.').setRequired(true)
    .setChoices(GROUPS.map((g, i) => first.createChoice(g, pages[i])));
  form.moveItem(first.getIndex(), 0);
  for (let i = 1; i < pages.length; i++) pages[i].setGoToPage(FormApp.PageNavigationType.SUBMIT);  // = after the page before it
  console.log('BİTTİ: ' + form.getItems().length + ' öğe. Önizleme: ' + form.getPublishedUrl());
}
